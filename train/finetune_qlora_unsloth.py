"""LoRA SFT of a small open VLM into TryOn-Judge with Unsloth (Colab free T4).

16-bit LoRA is the default; 4-bit QLoRA is kept only as an ablation. (The file keeps its historical
``qlora`` name so old links and Colab bookmarks still work.)

    pip install -r train/requirements-colab.txt
    python train/finetune_qlora_unsloth.py --data data/synth --model-id unsloth/Qwen3.5-2B --max-steps 600
    python train/finetune_qlora_unsloth.py --quant 4bit --out outputs/abl_qlora ...        # QLoRA ablation
    python train/finetune_qlora_unsloth.py --lora-r 4 --max-steps 200 --eval-preds preds/abl_r4.jsonl ...

Why 16-bit (from Unsloth's Qwen3.5 fine-tuning guide, read Dec 2026):
  * QLoRA (4-bit) is **not recommended** for Qwen3.5: its quantisation differences are higher than usual.
  * bf16/16-bit LoRA of Qwen3.5-2B needs about 5 GB VRAM, so it fits a 15 GB T4 without 4-bit.
  * Qwen3.5 needs **transformers v5**. Training can look slow on a T4 because of custom Mamba Triton kernels.
  * T4 has no bf16; Unsloth falls back to fp16 (``is_bf16_supported()`` is False). Verify on your runtime.
  * GRPO on Qwen3.5 must use ``fast_inference=False`` (no vLLM support), which is slow on a T4.
  * A wrong chat template / EOS token is the usual cause of a worse exported (GGUF) model.
If Qwen3.5 does not load in your Unsloth version, use the fallback ``unsloth/Qwen3-VL-2B-Instruct``.

Steps: load base (16-bit or 4-bit) -> attach LoRA (vision and/or language) -> SFT on chat records whose
assistant turn is strict JSON (with a defect bbox) -> save adapter + train_stats.json (time, peak VRAM)
-> optional in-process eval on the test split -> optional merge 16-bit / GGUF / Hub push.

Model ids (check the exact id + licence on the Hub before running; any Unsloth-supported VLM works):
  unsloth/Qwen3.5-2B               (default; Qwen3.5 small, image-text-to-text; needs transformers v5)
  unsloth/Qwen3-VL-2B-Instruct     (fallback if your Unsloth/transformers predates Qwen3.5)
  unsloth/gemma-4-E2B-it           (Gemma 4 E2B — verify id/licence on the Hub)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.schema import JUDGE_PROMPT  # noqa: E402

DEFAULT_MODEL = os.environ.get("TRYON_JUDGE_BASE", "unsloth/Qwen3.5-2B")
FALLBACK_MODEL = "unsloth/Qwen3-VL-2B-Instruct"
QUANT_CHOICES = ("16bit", "4bit")

# Ablation grid used by the notebook (each run ~200 steps). Kept here so it is versioned and testable.
ABLATIONS = [
    {"name": "r4_vision", "lora_r": 4, "vision": True, "quant": "16bit"},
    {"name": "r16_vision", "lora_r": 16, "vision": True, "quant": "16bit"},
    {"name": "r64_vision", "lora_r": 64, "vision": True, "quant": "16bit"},
    {"name": "r16_language_only", "lora_r": 16, "vision": False, "quant": "16bit"},
    {"name": "r16_vision_qlora4bit", "lora_r": 16, "vision": True, "quant": "4bit"},
]


def method_label(quant: str) -> str:
    """User-facing name of the fine-tuning method for a --quant value."""
    if quant not in QUANT_CHOICES:
        raise ValueError(f"quant must be one of {QUANT_CHOICES}")
    return "LoRA (16-bit)" if quant == "16bit" else "QLoRA (4-bit, ablation)"


def load_kwargs(quant: str) -> dict:
    """Keyword arguments for ``FastVisionModel.from_pretrained``."""
    if quant not in QUANT_CHOICES:
        raise ValueError(f"quant must be one of {QUANT_CHOICES}")
    return {"load_in_4bit": quant == "4bit", "use_gradient_checkpointing": "unsloth"}


def ablation_args(ab: dict, data: str, out_root: str, max_steps: int = 200, eval_limit: int = 200) -> list[str]:
    """CLI argument list for one ablation run of this script."""
    out = f"{out_root}/{ab['name']}"
    args = ["--data", data, "--out", out, "--lora-r", str(ab["lora_r"]), "--quant", ab["quant"],
            "--max-steps", str(max_steps), "--eval-preds", f"preds/abl_{ab['name']}.jsonl",
            "--eval-limit", str(eval_limit)]
    if not ab["vision"]:
        args.append("--no-vision-lora")
    return args


def record_prompt(rec: dict) -> str:
    """The prompt the record was generated with (v2 bbox prompt for new datasets, v1 for old ones)."""
    try:
        return next(c["text"] for c in rec["messages"][0]["content"] if c.get("type") == "text")
    except (KeyError, IndexError, StopIteration):
        return JUDGE_PROMPT


def to_unsloth_conversation(rec: dict, data_dir: Path, image_size: int | None = None) -> dict:
    """Synth JSONL record -> Unsloth vision SFT sample (PIL image inline)."""
    from PIL import Image

    img = Image.open(data_dir / rec["image"]).convert("RGB")
    if image_size:
        img = img.resize((image_size, image_size))
    return {"messages": [
        {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": record_prompt(rec)}]},
        {"role": "assistant", "content": [{"type": "text", "text": rec["target"]}]},
    ]}


def load_records(data_dir: Path, split: str, limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in open(data_dir / f"{split}.jsonl")]
    return rows[:limit] if limit else rows


def generate_judgement(model, tokenizer, img, prompt: str, max_new_tokens: int = 200) -> tuple[str, float]:
    """Greedy-decode one judgement with an Unsloth vision model (GPU). Returns (raw text, latency s)."""
    import torch

    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
    inputs = tokenizer(img, text, add_special_tokens=False, return_tensors="pt").to("cuda")
    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True), dt


def score_split(model, tokenizer, data_dir: Path, split: str, limit: int | None, image_size: int | None,
                out_path: str) -> int:
    from PIL import Image

    from baseline.data import write_jsonl
    from core.schema import parse_judgement

    recs = load_records(data_dir, split, limit)
    rows = []
    for i, r in enumerate(recs):
        img = Image.open(data_dir / r["image"]).convert("RGB")
        if image_size:
            img = img.resize((image_size, image_size))
        raw, dt = generate_judgement(model, tokenizer, img, record_prompt(r))
        if i == 0:  # first call includes CUDA warm-up; re-run so latency stats are fair
            raw, dt = generate_judgement(model, tokenizer, img, record_prompt(r))
        rows.append({"id": r["id"], "raw": raw, "latency_s": dt, "parsed": parse_judgement(raw).to_dict()})
    write_jsonl(out_path, rows)
    return len(rows)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--quant", choices=QUANT_CHOICES, default="16bit",
                    help="16bit = LoRA on a 16-bit base (default, recommended for Qwen3.5); "
                         "4bit = QLoRA (ablation only; Unsloth does not recommend it for Qwen3.5)")
    ap.add_argument("--out", default="outputs/tryon-judge")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--image-size", type=int, default=384, help="resize images (fewer vision tokens = faster)")
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--epochs", type=float, default=None, help="overrides --max-steps if set")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=None, help="default: = --lora-r")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--no-vision-lora", action="store_true", help="only tune language layers (ablation)")
    ap.add_argument("--eval-preds", default=None, help="after training, score --eval-split and write predictions")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--merge-16bit", action="store_true")
    ap.add_argument("--gguf", default=None, help="e.g. q4_k_m or q8_0 — export GGUF after training")
    ap.add_argument("--push-to-hub", default=None, help="repo id, e.g. aishwaryanevrekar/tryon-judge-lora (needs HF_TOKEN)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)

    from unsloth import FastVisionModel, is_bf16_supported  # import unsloth first (patches trl/transformers)
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer
    import torch

    data_dir = Path(a.data)
    train_recs = load_records(data_dir, "train", a.max_train)
    train_ds = [to_unsloth_conversation(r, data_dir, a.image_size) for r in train_recs]
    print(f"train samples: {len(train_ds)}  model: {a.model_id}  method: {method_label(a.quant)}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model, tokenizer = FastVisionModel.from_pretrained(a.model_id, **load_kwargs(a.quant))
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=not a.no_vision_lora,  # few-pixel offsets live in the vision tower
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=a.lora_r, lora_alpha=a.lora_alpha or a.lora_r, lora_dropout=0, bias="none", random_state=3407,
    )
    FastVisionModel.for_training(model)

    args = SFTConfig(
        per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        warmup_steps=10,
        max_steps=-1 if a.epochs else a.max_steps,
        num_train_epochs=a.epochs or 1,
        learning_rate=a.lr,
        fp16=not is_bf16_supported(),   # T4: fp16
        bf16=is_bf16_supported(),
        logging_steps=10,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        output_dir=a.out + "/checkpoints",
        save_steps=200,
        report_to="none",
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=a.max_seq_len,
    )
    trainer = SFTTrainer(model=model, tokenizer=tokenizer, data_collator=UnslothVisionDataCollator(model, tokenizer),
                         train_dataset=train_ds, args=args)
    t0 = time.time()
    stats = trainer.train()
    train_s = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    print(stats)

    out = Path(a.out)
    lora_dir = out / "lora"
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)
    (out / "trainer_log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    info = {"model_id": a.model_id, "method": method_label(a.quant), "quant": a.quant, "lora_r": a.lora_r,
            "vision_lora": not a.no_vision_lora, "max_steps": a.max_steps, "n_train": len(train_ds),
            "train_seconds": round(train_s, 1), "peak_vram_gb": round(peak_gb, 2) if peak_gb else None,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "metrics": getattr(stats, "metrics", {})}
    (out / "train_stats.json").write_text(json.dumps(info, indent=2))
    print(f"saved LoRA adapter -> {lora_dir}\n{json.dumps(info, indent=2)}")

    if a.eval_preds:
        FastVisionModel.for_inference(model)
        n = score_split(model, tokenizer, data_dir, a.eval_split, a.eval_limit, a.image_size, a.eval_preds)
        print(f"scored {n} {a.eval_split} images -> {a.eval_preds}")
    if a.merge_16bit:
        model.save_pretrained_merged(str(out / "merged_16bit"), tokenizer, save_method="merged_16bit")
    if a.gguf:
        # Writes the language-model GGUF (+ an mmproj vision projector file for supported VLMs).
        # If your Unsloth/llama.cpp version does not support the architecture's projector yet, use
        # llama.cpp's convert_hf_to_gguf.py on merged_16bit/ (with --mmproj) instead.
        model.save_pretrained_gguf(str(out / "gguf"), tokenizer, quantization_method=a.gguf)
    if a.push_to_hub:
        token = os.environ["HF_TOKEN"]
        model.push_to_hub(a.push_to_hub, token=token)
        tokenizer.push_to_hub(a.push_to_hub, token=token)


if __name__ == "__main__":
    main()
