# TryOn-Judge evaluation report

Synthetic test split, HF Jobs l4x1 (not a T4). Model: unsloth/Qwen3.5-2B.

## Overall

| System | n | Verdict acc | κ (verdict) | Macro-F1 (defects) | Exact match | JSON valid | JSON strict | Latency mean (ms) | p95 (ms) | $/1k judgements |
|---|---|---|---|---|---|---|---|---|---|---|
| CNN ResNet18 (ImageNet) | 280 | 0.914 | 0.820 | 0.762 | 0.707 | 1.000 | 1.000 | 18.1 | 22.0 | 0.0040 |
| Base VLM zero-shot | 280 | 0.693 | 0.259 | 0.177 | 0.286 | 1.000 | 1.000 | 2167.1 | 2439.8 | 0.4816 |
| TryOn-Judge LoRA (16-bit) | 280 | 0.868 | 0.720 | 0.499 | 0.500 | 1.000 | 1.000 | 1287.9 | 1731.3 | 0.2862 |
| Trivial: always pass | 280 | 0.364 | 0.000 | 0.000 | 0.364 | 1.000 | 1.000 | – | – | – |
| Trivial: always fail (all defects) | 280 | 0.636 | 0.000 | 0.346 | 0.000 | 1.000 | 1.000 | – | – | – |

## Per-defect precision / recall / F1

| System | floating_offset | wrong_scale | wrong_rotation | missing_occlusion |
|---|---|---|---|---|
| CNN ResNet18 (ImageNet) | 0.90 / 0.84 / **0.87** (n=73) | 0.64 / 0.44 / **0.52** (n=57) | 0.84 / 0.93 / **0.88** (n=55) | 0.77 / 0.80 / **0.78** (n=50) |
| Base VLM zero-shot | 0.33 / 0.89 / **0.48** (n=73) | 0.32 / 0.18 / **0.23** (n=57) | 0.00 / 0.00 / **0.00** (n=55) | 0.00 / 0.00 / **0.00** (n=50) |
| TryOn-Judge LoRA (16-bit) | 0.56 / 0.53 / **0.55** (n=73) | 0.42 / 0.65 / **0.51** (n=57) | 0.51 / 0.35 / **0.41** (n=55) | 0.77 / 0.40 / **0.53** (n=50) |
| Trivial: always pass | 0.00 / 0.00 / **0.00** (n=73) | 0.00 / 0.00 / **0.00** (n=57) | 0.00 / 0.00 / **0.00** (n=55) | 0.00 / 0.00 / **0.00** (n=50) |
| Trivial: always fail (all defects) | 0.26 / 1.00 / **0.41** (n=73) | 0.20 / 1.00 / **0.34** (n=57) | 0.20 / 1.00 / **0.33** (n=55) | 0.18 / 1.00 / **0.30** (n=50) |

## Localisation (gold fail frames with a box; missing box = IoU 0)

| System | n | Box given | Mean IoU | Mean IoU (when given) | IoU≥0.5 | Detect + localise |
|---|---|---|---|---|---|---|
| CNN ResNet18 (ImageNet) | 178 | 0.000 | 0.000 | – | 0.000 | 0.000 |
| Base VLM zero-shot | 178 | 0.899 | 0.116 | 0.129 | 0.034 | 0.034 |
| TryOn-Judge LoRA (16-bit) | 178 | 0.871 | 0.801 | 0.920 | 0.871 | 0.871 |

_Detect + localise = verdict "fail" **and** IoU ≥ 0.5 (SalArt-VQA-style chained scoring). Judges that emit no boxes (CNN) score 0 here by construction._

## By accessory (verdict accuracy / macro-F1)

| System | earring | ring |
|---|---|---|
| CNN ResNet18 (ImageNet) | 0.822 / 0.640 | 0.966 / 0.814 |
| Base VLM zero-shot | 0.624 / 0.102 | 0.732 / 0.210 |
| TryOn-Judge LoRA (16-bit) | 0.713 / 0.269 | 0.955 / 0.551 |
| Trivial: always pass | 0.386 / 0.000 | 0.352 / 0.000 |
| Trivial: always fail (all defects) | 0.614 / 0.312 | 0.648 / 0.362 |

## Fail recall by defect severity

| System | minor | major |
|---|---|---|
| CNN ResNet18 (ImageNet) | 0.868 (n=76) | 0.912 (n=102) |
| Base VLM zero-shot | 0.868 (n=76) | 0.922 (n=102) |
| TryOn-Judge LoRA (16-bit) | 0.776 (n=76) | 0.941 (n=102) |
| Trivial: always pass | 0.000 (n=76) | 0.000 (n=102) |
| Trivial: always fail (all defects) | 1.000 (n=76) | 1.000 (n=102) |

## Plots

![f1_per_defect.png](f1_per_defect.png)
![latency.png](latency.png)

_Unparsable outputs count as wrong verdicts and as 'no defects'. Cost = mean sequential latency × 1000 × hardware $/h (prices: CNN ResNet18 (ImageNet)=$0.8/h, Base VLM zero-shot=$0.8/h, TryOn-Judge LoRA (16-bit)=$0.8/h)._
