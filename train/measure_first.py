"""TryOn-Judge v2: measure first, then judge.

What changed against v1 (``finetune_qlora_unsloth.py``):
  * the loss covers the answer only (v1 also trained on the ~400 constant prompt tokens);
  * the answer states box, offset, scale, tilt and layering BEFORE the defects and the verdict,
    so the verdict is conditioned on the measurements (v1 had to emit the verdict first);
  * more frames, with extra earrings (v1's errors were mostly earrings), and images upscaled so the
    accessory covers more vision tokens.

    python -m train.measure_first train --data data/real data/synth --out outputs/v2
    python -m train.measure_first score --data data/synth --split val --adapter outputs/v2/lora --out preds/v2_val.jsonl

The compact answer is converted to the project's standard {"verdict","defects","bbox","reason"} schema;
``reason`` is written by code from the model's own measurements.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from core.schema import DEFECTS, build_target, parse_judgement
from synth.generate import make_reason

MODEL = "unsloth/Qwen3.5-2B"
PROMPT = (
    "You are TryOn-Judge, a strict quality inspector for virtual try-on images of jewellery: ring, earring, necklace, bracelet, "
    "nose_pin, bindi or maang_tikka. Measure the jewellery first, then judge it.\n\nDefect types:\n"
    "- floating_offset: it is displaced from where it belongs (finger, ear lobe, base of the neck, wrist, nostril, between the "
    "brows, centre of the hairline)\n"
    "- wrong_scale: it is clearly too large or too small for that body part\n"
    "- wrong_rotation: a ring or bracelet does not run across the limb, or hanging jewellery does not hang straight down\n"
    "- missing_occlusion: a part that should be hidden is drawn on top, such as the back of a band over the finger, wrist or throat, "
    "or an earring over the hair\n\n"
    'Answer with ONLY this JSON object:\n{"kind": the product, "box": [x0, y0, x1, y1] on a 0-1000 grid, '
    '"offset": distance from its place in widths of that body part, "scale": size relative to a natural fit, '
    '"tilt": degrees off the natural angle or null, "layering": "ok" or "wrong" or "none", '
    '"defects": [...], "verdict": "pass" or "fail"}'
)


def target(rec: dict) -> str:
    p = rec["params"]
    layer = "none" if not p["occlusion_applicable"] else "ok" if p["occlusion_on"] else "wrong"
    return json.dumps({
        "kind": p["kind"], "box": p["accessory_bbox"], "offset": round(p["offset_norm"], 1), "scale": round(p["scale"], 2),
        "tilt": int(5 * round(abs(p["rotation_deg"]) / 5)) if p["rotation_applicable"] else None,
        "layering": layer, "defects": rec["defects"], "verdict": rec["verdict"]})


def to_standard(raw: str) -> str:
    """Compact answer -> standard judge JSON. Anything unusable is returned as is and scored as invalid."""
    try:
        o = json.loads(raw.strip())
        defects = [d for d in DEFECTS if d in o["defects"]]
        p = {"kind": o["kind"], "offset_norm": float(o["offset"]), "scale": float(o["scale"]), "rotation_deg": float(o["tilt"] or 0)}
        return build_target(defects, make_reason(p, defects), o["box"] if defects else None)
    except Exception:  # noqa: BLE001
        return raw


def records(data: str, split: str) -> list[dict]:
    rows = [json.loads(x) for x in open(Path(data) / f"{split}.jsonl")]
    for r in rows:
        r["_path"] = str(Path(data) / r["image"])
    return rows


def load_image(path: str, size: int):
    from PIL import Image

    return Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)


def train(a) -> None:
    from unsloth import FastVisionModel, is_bf16_supported  # first: patches trl/transformers
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer
    import torch
    from concurrent.futures import ThreadPoolExecutor

    recs = [r for d in a.data for r in records(d, "train")]
    held = {r["id"] for d in a.data for f in Path(d).glob("*.jsonl") if f.stem != "train" for r in records(d, f.stem)}
    assert not held & {r["id"] for r in recs}, "held-out frame in the training set"
    random.Random(0).shuffle(recs)
    if a.limit:
        recs = recs[:a.limit]
    with ThreadPoolExecutor(8) as ex:
        imgs = list(ex.map(lambda r: load_image(r["_path"], a.image_size), recs))
    ds = [{"messages": [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]},
                        {"role": "assistant", "content": [{"type": "text", "text": target(r)}]}]} for r, im in zip(recs, imgs)]
    print("train frames", len(ds), flush=True)
    model, tok = FastVisionModel.from_pretrained(MODEL, load_in_4bit=False, use_gradient_checkpointing=False)
    model = FastVisionModel.get_peft_model(
        model, finetune_vision_layers=True, finetune_language_layers=True, finetune_attention_modules=True,
        finetune_mlp_modules=True, r=a.lora_r, lora_alpha=a.lora_r, lora_dropout=0, bias="none", random_state=3407,
        use_gradient_checkpointing=False)
    FastVisionModel.for_training(model)
    coll = UnslothVisionDataCollator(model, tok, resize=(a.image_size, a.image_size), train_on_responses_only=True,
                                     pad_to_multiple_of=64,  # one text length for nearly every batch, so nothing is recompiled
                                     instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")
    b = coll(ds[:2])
    n_ans = int((b["labels"] != -100).sum()) / 2
    print("tokens/sample", b["input_ids"].shape[1], "| answer tokens in loss", n_ans, "| image grid", b["image_grid_thw"][:1].tolist(), flush=True)
    assert 20 < n_ans < 200, "loss mask is wrong"
    steps = a.max_steps or int(a.epochs * len(ds) / a.batch_size)
    args = SFTConfig(per_device_train_batch_size=a.batch_size, gradient_accumulation_steps=1, warmup_steps=min(100, steps // 10),
                     max_steps=steps, learning_rate=a.lr, bf16=is_bf16_supported(), fp16=not is_bf16_supported(),
                     logging_steps=25, optim="adamw_torch", weight_decay=0.01, lr_scheduler_type="cosine", max_grad_norm=1.0,
                     seed=3407, output_dir=a.out + "/ckpt", save_strategy="no", report_to="none", remove_unused_columns=False,
                     dataloader_num_workers=4, dataset_text_field="", dataset_kwargs={"skip_prepare_dataset": True}, max_length=4096)
    tr = SFTTrainer(model=model, tokenizer=tok, data_collator=coll, train_dataset=ds, args=args)
    from transformers import TrainerCallback

    ends: list[float] = []

    class Clock(TrainerCallback):
        def on_step_end(self, *_, **__):
            torch.cuda.synchronize()
            ends.append(time.time())

    tr.add_callback(Clock())
    t0 = time.time()
    tr.train()
    dt = time.time() - t0
    gaps = sorted(y - x for x, y in zip(ends[len(ends) // 2:], ends[len(ends) // 2 + 1:]))
    steady = sum(gaps) / len(gaps) if gaps else dt / steps  # mean over the second half, after warm-up
    print("steady s/step", round(steady, 3), "| slowest", round(gaps[-1], 2) if gaps else None, flush=True)
    out = Path(a.out)
    model.save_pretrained(out / "lora")
    tok.save_pretrained(out / "lora")
    (out / "train_stats.json").write_text(json.dumps({
        "model_id": MODEL, "steps": steps, "batch_size": a.batch_size, "n_train": len(ds), "lr": a.lr, "lora_r": a.lora_r,
        "image_size": a.image_size, "train_seconds": round(dt, 1), "s_per_step": dt / steps, "s_per_step_steady": steady, "warmup_s": max(0.0, dt - steady * steps),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "gpu": torch.cuda.get_device_name(0),
        "log": tr.state.log_history}, indent=1))
    print("trained", steps, "steps,", round(dt / steps, 3), "s/step", flush=True)


def score(a) -> None:
    from unsloth import FastVisionModel
    import torch

    model, tok = FastVisionModel.from_pretrained(a.adapter, load_in_4bit=False)
    FastVisionModel.for_inference(model)
    getattr(tok, "tokenizer", tok).padding_side = "left"
    text = tok.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
                                   add_generation_prompt=True, tokenize=False)

    def run(paths):
        enc = tok(images=[load_image(p, a.image_size) for p in paths], text=[text] * len(paths), padding=True,
                  add_special_tokens=False, return_tensors="pt").to("cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o = model.generate(**enc, max_new_tokens=160, do_sample=False, use_cache=True, output_scores=True, return_dict_in_generate=True)
        g = o.sequences
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        new = g[:, enc["input_ids"].shape[1]:]
        return tok.batch_decode(new, skip_special_tokens=True), dt, [p_fail(n, [s[j] for s in o.scores]) for j, n in enumerate(new)]

    ids = {v: getattr(tok, "tokenizer", tok).encode(v, add_special_tokens=False)[0] for v in ("pass", "fail")}

    def p_fail(seq, scores) -> float | None:
        """Probability of "fail" against "pass" at the verdict, the last place either word is written."""
        for k in range(len(seq) - 1, -1, -1):
            if int(seq[k]) in ids.values():
                return float(torch.softmax(torch.stack([scores[k][ids["pass"]], scores[k][ids["fail"]]]).float(), 0)[1])
        return None

    recs = records(a.data[0], a.split)[: a.limit or None]
    run([recs[0]["_path"]])
    lat = [run([r["_path"]])[1] for r in recs[: a.latency_n]]  # one image at a time, as a judge would run
    rows = []
    for i in range(0, len(recs), a.eval_batch):
        part = recs[i:i + a.eval_batch]
        out, _, pf = run([r["_path"] for r in part])
        for r, raw, q in zip(part, out, pf):
            rows.append({"id": r["id"], "raw": raw, "p_fail": q, "latency_s": lat[len(rows)] if len(rows) < len(lat) else None,
                         "parsed": parse_judgement(to_standard(raw)).to_dict()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    G = {r["id"]: r for r in recs}
    print(a.split, len(rows), "verdict acc", sum(r["parsed"]["verdict"] == G[r["id"]]["verdict"] for r in rows) / len(rows), flush=True)
    print(rows[0]["raw"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "score"])
    ap.add_argument("--data", nargs="+", required=True, help="train: every folder's train split; score: the first folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--image-size", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--latency-n", type=int, default=30)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    a = ap.parse_args(argv)
    (train if a.cmd == "train" else score)(a)


if __name__ == "__main__":
    main()
