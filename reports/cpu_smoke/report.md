# TryOn-Judge evaluation report

**Synthetic data, CNN baseline, CPU smoke run.** ResNet18 trained from random init (no ImageNet weights available offline) for 20 epochs on 2,409 synthetic frames at 192 px, 4 CPU cores, ~25 min. Test split = 280 synthetic frames (seed 0). Latency measured on the same 4-core CPU, batch size 1.

## Overall

| System | n | Verdict acc | κ (verdict) | Macro-F1 (defects) | Exact match | JSON valid | JSON strict | Latency mean (ms) | p95 (ms) | $/1k judgements |
|---|---|---|---|---|---|---|---|---|---|---|
| CNN ResNet18 (random init, CPU) | 280 | 0.636 | 0.000 | 0.334 | 0.021 | 1.000 | 1.000 | 10.5 | 11.1 | 0.0001 |
| Trivial: always pass | 280 | 0.364 | 0.000 | 0.000 | 0.364 | 1.000 | 1.000 | – | – | – |
| Trivial: always fail (all defects) | 280 | 0.636 | 0.000 | 0.346 | 0.000 | 1.000 | 1.000 | – | – | – |
| Qwen3.5-2B zero-shot | TBD — run notebook | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| TryOn-Judge (Qwen3.5-2B QLoRA) | TBD — run notebook | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## Per-defect precision / recall / F1

| System | floating_offset | wrong_scale | wrong_rotation | missing_occlusion |
|---|---|---|---|---|
| CNN ResNet18 (random init, CPU) | 0.26 / 1.00 / **0.41** (n=73) | 0.20 / 1.00 / **0.34** (n=57) | 0.20 / 0.69 / **0.31** (n=55) | 0.20 / 0.46 / **0.28** (n=50) |
| Trivial: always pass | 0.00 / 0.00 / **0.00** (n=73) | 0.00 / 0.00 / **0.00** (n=57) | 0.00 / 0.00 / **0.00** (n=55) | 0.00 / 0.00 / **0.00** (n=50) |
| Trivial: always fail (all defects) | 0.26 / 1.00 / **0.41** (n=73) | 0.20 / 1.00 / **0.34** (n=57) | 0.20 / 1.00 / **0.33** (n=55) | 0.18 / 1.00 / **0.30** (n=50) |

## By accessory (verdict accuracy / macro-F1)

| System | earring | ring |
|---|---|---|
| CNN ResNet18 (random init, CPU) | 0.614 / 0.254 | 0.648 / 0.343 |
| Trivial: always pass | 0.386 / 0.000 | 0.352 / 0.000 |
| Trivial: always fail (all defects) | 0.614 / 0.312 | 0.648 / 0.362 |

## Fail recall by defect severity

| System | minor | major |
|---|---|---|
| CNN ResNet18 (random init, CPU) | 1.000 (n=76) | 1.000 (n=102) |
| Trivial: always pass | 0.000 (n=76) | 0.000 (n=102) |
| Trivial: always fail (all defects) | 1.000 (n=76) | 1.000 (n=102) |

## Plots

![f1_per_defect.png](f1_per_defect.png)
![latency.png](latency.png)

_Unparsable outputs count as wrong verdicts and as 'no defects'. Cost = mean sequential latency × 1000 × hardware $/h (prices: CNN ResNet18 (random init, CPU)=$0.05/h)._
