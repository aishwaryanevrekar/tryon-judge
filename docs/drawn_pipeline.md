# Drawn-picture pipeline, Colab notebook and other tools

This is the round 1 pipeline: everything is drawn, so it needs no photo downloads. For results and the real-photo model see the [README](../README.md).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aishwaryanevrekar/tryon-judge/blob/main/train/finetune_qlora_unsloth.ipynb)

**How labels and boxes are made.** Each frame samples perturbation parameters (offset in finger-, lobe- or foot-heights,
scale factor, rotation in degrees, occlusion on or off). `synth.generate.derive_labels()` turns the parameters into labels.
Clean frames get small "jitter" values, with a deliberate gap between the jitter and defect ranges (offset 0–0.12 vs
0.45–1.6 widths, scale 0.92–1.08 vs ≤0.75 / ≥1.35, rotation ≤8° vs 25–75°), so labels are unambiguous; `--difficulty hard`
narrows the gap. The gold box is the accessory's full drawn extent on a 0–1000 grid (`null` for a pass).
Adding boxes and shoes did not change existing data: the same seed renders byte-identical ring and earring frames.

## Quickstart (CPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or plain `pip install torch torchvision`
pip install -r requirements-dev.txt

pytest                                       # CPU only, no model downloads

# 1) synthetic data: 3,000 frames at 384 px (add --shoe-fraction 0.2 for shoes, --no-bbox for v1 targets)
python -m synth.generate --out data/synth --n 3000 --seed 0 --workers 4
python -m synth.counterfactuals --data data/synth --split train      # clean twins, for the in-context judge

# 2) CNN baseline (--pretrained = ImageNet init; needs internet, strongly recommended)
python -m baseline.train_cnn --data data/synth --out runs/cnn_resnet18 --epochs 20 --img-size 192 --pretrained

# 3) score + report
python -m eval.run_judge --backend cnn --cnn-run runs/cnn_resnet18 --data data/synth --split test --out preds/cnn.jsonl
python -m eval.evaluate --data data/synth --split test --out reports/cnn \
    --pred "CNN ResNet18=preds/cnn.jsonl" --price "CNN ResNet18=0.05" --placeholder "TryOn-Judge (LoRA)"

# 4) demo
TRYON_JUDGE_CNN_RUN=runs/cnn_resnet18 python app.py
```

**Training-free in-context judge** (any OpenAI-compatible endpoint that accepts several images, e.g. llama.cpp `llama-server`):

```bash
python -m eval.run_judge --backend icl --base-url http://localhost:8080/v1 --icl-bank data/synth \
    --embedder siglip --icl-k 8 --data data/synth --split test --out preds/icl_k8.jsonl
```

`--embedder pixel` needs no download (weak retrieval); `clip`, `siglip` or `hf:<model id>` use transformers. Demos come in
opposite-label pairs (a defective frame next to its clean twin), most similar pair last; the query frame and its twin are
never shown as demos. This reproduces ArtifactLens' retrieval + counterfactual demos only, not its GroundingDINO
specialists or DSPy prompt optimisation.

**Real backgrounds.** Put hand or ear photos in a folder with a `keypoints.json`
(`{"img.jpg": {"kind": "ring", "anchor": [x, y], "tip": [x, y], "width": px}}`; see `synth/keypoints.py`), or
`pip install mediapipe` for automatic anchors, then `python -m synth.generate --photos my_photos/ --out data/real_comp --n 1000`.

## Fine-tuning the VLM on Colab (free T4)

1. Open the notebook with the Colab badge at the top and choose **Runtime → T4 GPU**.
2. Check `MODEL_ID`. The default is `unsloth/Qwen3.5-2B`, which needs **transformers v5**. If your Unsloth install brings
   transformers 4.x, the notebook switches to the fallback `unsloth/Qwen3-VL-2B-Instruct`. Check the exact id and licence on the Hub.
3. Run all cells: data with boxes → zero-shot score → **LoRA on a 16-bit base** (vision + language, r=16, 600 steps × 8
   samples; training time and peak VRAM are logged) → fine-tuned score → ImageNet CNN → report → GGUF export.
4. Optional switches: `RUN_ICL` (needs an endpoint), `RUN_DPO` (hard-negative DPO with TRL `DPOTrainer`), `RUN_ABLATIONS`
   (rank 4/16/64, language-only, 4-bit QLoRA).

Qwen3.5 notes from Unsloth's docs: training can look slow on a T4 because of custom Mamba Triton kernels; a T4 has no
bf16, so it trains in fp16; GRPO would need `fast_inference=False` (no vLLM), which is why the RL step here is DPO.

Script equivalent:

```bash
python train/finetune_qlora_unsloth.py --data data/synth --model-id unsloth/Qwen3.5-2B --max-steps 600 \
    --eval-preds preds/finetuned.jsonl --gguf q4_k_m            # --quant 16bit is the default
python train/finetune_qlora_unsloth.py --quant 4bit --out outputs/abl_qlora ...  # QLoRA ablation
```

(The file name keeps the historical `qlora` so existing links work.)

**CPU inference of the fine-tuned model** (llama.cpp):

```bash
llama-server -m tryon-judge-Q4_K_M.gguf --mmproj mmproj-F16.gguf --port 8080 -c 4096
python -m eval.run_judge --backend openai --base-url http://localhost:8080/v1 --data data/synth --out preds/gguf_cpu.jsonl
TRYON_JUDGE_BACKEND=openai TRYON_JUDGE_BASE_URL=http://localhost:8080/v1 python app.py
```

A free **CPU Hugging Face Space** running this GGUF through llama.cpp is planned: [docs/space_plan.md](space_plan.md).

## Use it as a CI gate (and on AnchorBench)

`python -m eval.score_run --images renders/run_042/ --backend cnn --cnn-run runs/cnn --max-fail-rate 0.05` exits 1 when too
many frames of a try-on run are judged defective. [`integrations/anchorbench/`](../integrations/anchorbench/README.md) applies
the same gate to frames recorded from [AnchorBench](https://github.com/aishwaryanevrekar/anchorbench) (the companion
browser AR repo), with per-segment fail rates (static / slow / fast / occlusion) and a ready-to-copy GitHub Actions job.

