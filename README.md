# TryOn-Judge: a small vision-language model that checks jewellery try-on pictures

**Result: 97.1 % pass/fail accuracy on the 280 pictures where round 1 scored 86.8 % and a simpler CNN 91.4 %. On real photos from a source it
never saw, it scores 75.2 %, against 71.3 % for the best CNN.** It also names the fault and draws a box around the item, which the CNNs can't do.
The jewellery in every test is drawn on by this project's generator, so nothing here is measured on the output of a real try-on app.

[![tests](https://github.com/aishwaryanevrekar/tryon-judge/actions/workflows/tests.yml/badge.svg)](https://github.com/aishwaryanevrekar/tryon-judge/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aishwaryanevrekar/tryon-judge/blob/main/train/finetune_qlora_unsloth.ipynb)
[![HF Space: planned](https://img.shields.io/badge/%F0%9F%A4%97%20Space-planned%20(CPU%20%2B%20GGUF)-lightgrey)](docs/space_plan.md)
[![code: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![models: base-model licence](https://img.shields.io/badge/models-base%20model%20licence-lightgrey)](#licence-and-credits)
![python](https://img.shields.io/badge/python-3.10%2B-blue)

**No Colab?** The same GPU steps run as a Hugging Face Job: see [hf_jobs/README.md](hf_jobs/README.md) (commands, flavor, timeout, cost).

<!-- DEMO GIF: record ~10 s of app.py (upload a bad render → verdict JSON + red defect box), save as docs/demo.gif and
replace the line below with: ![demo](docs/demo.gif) -->
> **Demo GIF: TBD.** It will show the Gradio app judging a frame and drawing the defect box.

![synthetic training frames with their auto-derived labels and gold defect boxes](docs/samples_grid.png)
*Synthetic frames with labels and gold defect boxes, both derived from the perturbation parameters (no hand labelling).*

**What it is.** A small open vision-language model, LoRA-fine-tuned to answer one strict JSON object per try-on frame:

```json
{"verdict": "fail", "defects": ["floating_offset", "missing_occlusion"], "bbox": [543, 354, 647, 426],
 "reason": "The ring is 1.0 finger-widths away from the finger (floating); the back of the band is drawn over the finger."}
```

(That is the gold target of `samples/ring_floating_offset+missing_occlusion_000034.jpg`.) It is compared with three baselines on the same schema: the zero-shot base model, an ImageNet-initialised CNN, and a
training-free in-context judge (a frozen VLM with retrieved labelled demos, after ArtifactLens).

## Why

* Try-on systems need a cheap automated check that the accessory actually *sits* on the finger, lobe or foot. Perfect Corp
  launched nine generative try-on APIs covering rings, earrings, shoes and bags in January 2026
  ([BusinessWire](https://www.businesswire.com/news/home/20260115898437/en/Perfect-Corp.-Unveils-Range-of-New-Modular-APIs-to-Power-Next-Generation-of-Fashion-Virtual-Try-On-Experiences-Powered-by-Generative-AI)),
  but there is no published automatic measure of placement quality.
* 2026 work shows VLM judges can *detect* artifacts while failing to *localise* them (SalArt-VQA), and that frozen VLMs
  with good in-context demos can rival fine-tuned judges (ArtifactLens). TryOn-Judge tests both claims on a narrow,
  geometric defect taxonomy with a model small enough to fine-tune on a free T4 and run on a CPU (GGUF).

## Results

Round 2 (23 December 2026): Qwen3.5-2B with a LoRA, trained on 17,500 pictures made from real photos and 6,000 drawn ones. Products: ring, earring,
necklace, bracelet, nose pin, bindi and maang tikka. Each test set was scored once. Full tables: [reports/round2](reports/round2/report.md).

| Test set | Pictures | TryOn-Judge | CNN, 224 px | CNN, 384 px | CNN, round 1 recipe |
|---|---|---|---|---|---|
| Round 1's drawn pictures | 280 | **97.1** | 91.4 | 95.4 | 91.1 |
| Real photos, new people, same photo sources | 1,750 | 97.9 (97.1-98.5) | 97.8 | 97.9 | 54.1 |
| Real photos, new source, rings and bracelets only | 600 | **75.2** (71.6-78.5) | 71.3 | 71.2 | 61.7 |

Pass/fail accuracy in percent, with 95 % Wilson ranges in brackets.

The judge is better than both CNNs on the new source (McNemar p = 0.013 and 0.011). With new people from familiar sources it only ties them. On
the 280 drawn pictures its lead over the 384 px CNN is not statistically clear (p = 0.18).

| Product (250 pictures each, new people) | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Bindi | 99.2 | 99.1 | 99.1 | 99.1 |
| Maang tikka | 98.8 | 97.8 | 100.0 | 98.9 |
| Necklace, including mangalsutra | 98.4 | 98.7 | 98.7 | 98.7 |
| Nose pin | 98.0 | 97.5 | 98.3 | 97.9 |
| Ring | 97.6 | 98.7 | 97.4 | 98.0 |
| Bracelet | 97.2 | 98.1 | 97.5 | 97.8 |
| Earring | 96.0 | 94.8 | 96.5 | 95.7 |

**Main weakness: false alarms on a new photo source.** There the judge catches 346 of 368 faulty pictures, but wrongly rejects 127 of
232 good ones (rings 81.7 % accurate, bracelets 68.7 %). Most of those false alarms say "tilted". The likely cause is that 4,323 of the
4,363 ring and bracelet training photos show the finger or wrist within 30 degrees of vertical:

| Angle of the finger or wrist from vertical | Good rings rejected | Good bracelets rejected |
|---|---|---|
| Under 30 degrees | 4 of 40 | 4 of 25 |
| 30 to 60 degrees | 18 of 37 | 32 of 45 |
| Over 60 degrees | 25 of 39 | 44 of 46 |

Training on turned photos is the planned fix. It has not been tested yet.

**Where the item is:** the box is right (IoU of at least 0.5) for 98.2 % of faulty pictures with new people and 94.0 % on the new source.

**Combining the judge with the CNNs did not help.** It scored 98.2 % with new people (no clear difference, p = 0.24) and 72.5 % on the new source, which
is worse than the judge alone (p = 0.005).

<details>
<summary><b>Round 1 (22 December 2026)</b></summary>

280 fully drawn ring and earring pictures. Details: [reports/round1](reports/round1/report.md).

| System | Pass/fail accuracy | Defect macro-F1 | Box found |
|---|---|---|---|
| Base model, no training | 69.3 | 17.7 | 3.4 |
| TryOn-Judge, round 1 | 86.8 | 49.9 | 87.1 |
| CNN (ResNet18, ImageNet start) | 91.4 | 76.2 | none |

</details>

Every job, with its cost: [docs/run_log.md](docs/run_log.md).

## Try it on your own computer

```bash
uv run demo.py                 # opens a page: put jewellery on your own photo, or judge a finished try-on picture
uv run demo.py picture.jpg     # prints the verdict and saves picture_judged.jpg
```

It needs the trained adapter in `model/lora` (not in this repository) and downloads the base model once, about 4.5 GB. On an Apple M4 a picture takes about 9 to 14 seconds.

## What I learned / failure analysis

* **A CNN from random init is at chance here, and that is informative.** On CPU, a from-scratch ResNet18 (20 epochs,
  2.4k frames) matched the "always fail" row exactly: κ = 0, macro-F1 0.334 vs 0.346. Two more attempts (10k frames, a
  max-pool head) also stayed at chance. The defects are not solvable from low-level pixel statistics at that budget, so the
  synthetic set has no obvious shortcut, and the CNN baseline needs ImageNet features. Details: [docs/cpu_smoke.md](docs/cpu_smoke.md).
* **4-bit was the wrong default for Qwen3.5.** The first version of this repo used QLoRA. Unsloth's Qwen3.5 guide says
  4-bit QLoRA is not recommended for Qwen3.5 (larger quantisation error than usual), and 16-bit LoRA of the 2B needs about
  5 GB, which fits a T4 anyway. The default is now 16-bit LoRA, and QLoRA is an ablation row.
* **Classification alone hides failures.** A judge can say "fail" for the wrong reason. Every target now carries a defect box,
  and the report scores "detect + localise" the way SalArt-VQA chains its questions.
* **Counterfactual demos come for free in synthetic data.** Re-rendering a defective frame with the same seed and the
  perturbation removed gives its exact clean twin, which is the "visually similar, opposite label" demo ArtifactLens relies on.
* **Measure first, then decide.** Round 1 gave its verdict before looking at the details. In round 2 the model first writes down position, size, tilt and
  layering, and the verdict follows. This changed together with the data and resolution, so its own share of the gain is unknown.
* **A test with familiar photo sources hides the real problem.** 97.9 % there became 75.2 % on a new source, mostly because the training hands were upright.

## Architecture

```mermaid
flowchart LR
  subgraph S["synth/ (CPU)"]
    A["Procedural hands, ears, feet<br/>or real photos + keypoints"] --> B["Composite ring / earring / shoe<br/>+ controlled perturbations<br/>offset · scale · rotation · occlusion off"]
    B --> C["JSONL: image, defect labels, gold bbox,<br/>severity, chat target JSON"]
    B --> CF["counterfactual twins<br/>(same seed, defect removed)"]
  end
  C --> D["train/ (Colab T4)<br/>Unsloth LoRA SFT, 16-bit base<br/>(4-bit QLoRA, rank, vision ablations;<br/>optional hard-negative DPO)"]
  C --> E["baseline/ (CPU/GPU)<br/>ResNet18 / MobileNetV3"]
  CF --> ICL["eval/icl.py<br/>frozen VLM + SigLIP-retrieved demos"]
  D --> F["LoRA adapter → merged → GGUF"]
  F --> G["eval/backends<br/>transformers · OpenAI-compatible (llama.cpp) · CNN · ICL"]
  E --> G
  ICL --> G
  H["Human labels CSV<br/>(eval/label_cli.py)"] --> I
  G --> I["eval/evaluate.py<br/>P/R/F1 · κ · IoU · JSON validity<br/>latency · $/1k"]
  G --> K["app.py (Gradio)<br/>eval/score_run.py · integrations/anchorbench (CI gates)"]
```

| Defect | Ring | Earring | Shoe (side view) |
|---|---|---|---|
| `floating_offset` | ring displaced off the finger | earring not on the lobe | shoe not on the foot |
| `wrong_scale` | band too big or too small for the finger | too big or too small for the lobe | too big or too small for the foot |
| `wrong_rotation` | band not across the finger axis | drop/hoop not hanging with gravity (n/a for studs) | sole not along the foot / floor |
| `missing_occlusion` | back half of the band drawn over the finger | earring drawn over a hair lock that should cover it | shoe collar drawn over the trouser hem |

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

1. Open the notebook with the Colab badge above and choose **Runtime → T4 GPU**.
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

A free **CPU Hugging Face Space** running this GGUF through llama.cpp is planned: [docs/space_plan.md](docs/space_plan.md).

## Use it as a CI gate (and on AnchorBench)

`python -m eval.score_run --images renders/run_042/ --backend cnn --cnn-run runs/cnn --max-fail-rate 0.05` exits 1 when too
many frames of a try-on run are judged defective. [`integrations/anchorbench/`](integrations/anchorbench/README.md) applies
the same gate to frames recorded from [AnchorBench](https://github.com/aishwaryanevrekar/anchorbench) (the companion
browser AR repo), with per-segment fail rates (static / slow / fast / occlusion) and a ready-to-copy GitHub Actions job.

## Repository layout

```
core/schema.py            defect taxonomy, prompts (v2 with bbox, v1 without), strict target builder, robust JSON + bbox parser, IoU
synth/generate.py         dataset CLI (deterministic: seed + index → identical frame); rings, earrings, shoes; gold boxes
synth/render.py           procedural hands / ears / feet, rings / earrings / shoes, occlusion-aware compositing
synth/counterfactuals.py  exact clean twins of defective frames (for in-context demos)
synth/keypoints.py        real-photo anchors: keypoints.json sidecar or MediaPipe (optional)
train/finetune_qlora_unsloth.ipynb   Colab T4 notebook (zero-shot → LoRA → eval → GGUF; optional ICL, DPO, ablations)
train/finetune_qlora_unsloth.py      same pipeline as a script (--quant 16bit|4bit, --eval-preds, ablation grid)
train/dpo_pairs.py        hard-negative preference pairs for TRL DPOTrainer
baseline/train_cnn.py     ResNet18 / MobileNetV3 multi-label CNN (+ auxiliary offset/scale/rotation regression)
eval/backends.py          CNN · OpenAI-compatible (llama.cpp) · transformers · ICL judges, shared CLI flags
eval/icl.py               training-free in-context judge: pixel / CLIP / SigLIP retrieval, counterfactual demo pairs
eval/run_judge.py         run a judge over a split or an image folder → predictions JSONL
eval/evaluate.py          metrics (incl. IoU localisation), markdown report, plots; compares any number of judges
eval/label_cli.py         terminal labelling tool → human labels CSV (resumable)
eval/score_run.py         CI gate: fail the build if a try-on run has too many defective frames
integrations/anchorbench/ score AnchorBench recordings per segment + GitHub Actions gate snippet
app.py                    Gradio demo (verdict, scores, raw JSON, defect box overlay)
docs/                     cpu_smoke.md (pipeline validation), space_plan.md, samples grid
tests/                    pytest suite, CPU-only, no model downloads
samples/                  20 synthetic frames (rings, earrings, shoes) + labels with boxes
```

## Related work

* **ArtifactLens** (Burgess et al., [arXiv 2602.09475](https://arxiv.org/abs/2602.09475), 2026): frozen VLMs with
  CLIP-retrieved in-context demos (incl. counterfactual pairs), per-artifact specialists and DSPy prompt optimisation
  beat fine-tuned artifact detectors on generic image artifacts. `eval/icl.py` is a simplified reproduction used as
  the "do we need fine-tuning?" baseline.
* **SalArt-VQA** (Zhang et al., [arXiv 2606.12671](https://arxiv.org/abs/2606.12671), 2026): VLMs reach high artifact-presence
  recall but often fail the chained presence → region → box → description questions. TryOn-Judge's "detect + localise"
  score follows that chained idea.
* **JewelTry** (Niu et al., [arXiv 2609.16626](https://arxiv.org/abs/2609.16626), 2026): scale-aware, mask-free diffusion
  jewellery try-on with the JVTO-Bench dataset. It *generates* try-ons; TryOn-Judge *checks* them, including scale.
* **AnchorBench** (companion repo): real-time browser ring / earring / shoe AR with a tracking benchmark. Its recordings
  are the intended real-frame test set.

## Limitations (read before quoting any number)

* **Real photos, drawn jewellery.** Round 2 uses real people, but the jewellery and its faults are drawn on. No picture from a real try-on app has been
  scored, and there is no set labelled by people yet.
* **The new-source test covers rings and bracelets only.** For the other five products there is no evidence beyond familiar sources.
* **Labels are only as good as the perturbation model.** "Correct" means correct under this renderer's rules (ring seat at
  24–34% of the proximal phalanx, earring at the lobe piercing, gravity straight down, shoe on the floor line). Real
  engines have other failure modes (temporal jitter, lighting mismatch, metal shading, wrong-ear placement) that are not covered.
* **The gold box is the whole accessory**, not the exact defective pixels (e.g. only the back of the band for
  `missing_occlusion`). IoU therefore measures "found the broken accessory", not pixel-precise defect segmentation.
* **Small VLMs may miss few-pixel offsets.** 2B VLMs see the image as patch tokens. Use `--difficulty hard` and the
  severity table to measure where each judge breaks. If the CNN wins, that is a finding, not a bug.
* **Shoes are side views only** and are off by default (`--shoe-fraction`); bags are not implemented.
* **The in-context judge's quality depends on the served model and endpoint** (multi-image support, context length).
  Its CLIP/SigLIP embedders download weights; `--embedder pixel` is a weak, download-free fallback.
* **Cost numbers are a model, not a bill.** $/1k = mean sequential latency × 1000 × the hardware $/hour you pass with `--price`.
* MediaPipe Face Mesh has no true ear-lobe landmark, so earring anchors from it are approximate. Use the sidecar JSON for earrings.

## Licence and credits

Code: MIT © 2026 Aishwarya Nevrekar (see [CITATION.cff](CITATION.cff) to cite). Base models and any fine-tuned weights keep
the base model's licence (check the model card of the id you use). Built with Unsloth, TRL, PEFT, PyTorch/torchvision,
llama.cpp and Gradio.
