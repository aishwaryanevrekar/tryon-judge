# Pipeline validation: CPU smoke run (random-init CNN)

**This is not a baseline result.** It shows that the generator → training → judge → report pipeline runs end to end
on a CPU, and it produced one useful negative finding. The fair CNN baseline is the ImageNet-initialised ResNet18 that
was trained later on Hugging Face (`--pretrained`): it scored 91.4 %, see the [run log](run_log.md).

**Setup.** ResNet18 trained **from random init** (the build sandbox could not download ImageNet weights) for 20 epochs on
2,409 synthetic frames at 192 px (dataset: `--n 3000 --seed 0`, the README default). Training took about 25 min on
4 Xeon cores. The test split is 280 synthetic frames. Latency was measured on the same CPU, batch size 1.
Full report: [`reports/cpu_smoke/report.md`](../reports/cpu_smoke/report.md); run config: [`runs/cnn_resnet18/config.json`](../runs/cnn_resnet18/config.json).

| System | Verdict acc | κ (verdict) | Defect macro-F1 | Exact match | Latency (CPU, bs=1) |
|---|---|---|---|---|---|
| Trivial: always pass | 0.364 | 0.000 | 0.000 | 0.364 | – |
| Trivial: always fail (all defects) | 0.636 | 0.000 | 0.346 | 0.000 | – |
| CNN ResNet18, random init, CPU | 0.636 | 0.000 | 0.334 | 0.021 | 10.5 ms (p95 11.1) |

## What it shows

* **The from-scratch CNN learned nothing useful.** It flags almost every frame as failing, which makes it equivalent to
  the "always fail" reference row (κ = 0). Training loss stayed near the constant-prediction level (1.18 → 1.12).
* Two further CPU attempts also stayed at chance: a 10k-frame run (killed after 4 epochs, val macro-F1 0.13–0.26) and a
  global-max-pool head on 1.5k frames.
* So the defects are **not** solvable from low-level pixel statistics at this compute budget. That is decent evidence
  that the synthetic set has no trivial shortcut (e.g. a JPEG or colour artefact that leaks the label), and it shows
  that a CNN baseline needs ImageNet features (the notebook trains it with `--pretrained`) or much more compute.

## Reproduce

```bash
python -m synth.generate --out data/synth --n 3000 --seed 0 --workers 4
python -m baseline.train_cnn --data data/synth --out runs/cnn_resnet18 --epochs 20 --img-size 192
python -m eval.run_judge --backend cnn --cnn-run runs/cnn_resnet18 --data data/synth --split test --out preds/cnn.jsonl
python -m eval.evaluate --data data/synth --split test --out reports/cpu_smoke \
    --pred "CNN ResNet18 (random init, CPU)=preds/cnn.jsonl" --price "CNN ResNet18 (random init, CPU)=0.05"
```

Note: the smoke run predates the localisation upgrade, so its report has no localisation section (the CNN emits no
boxes in any case). Regenerating `data/synth` with the current code gives byte-identical images and labels; records only
gain `bbox` fields.
