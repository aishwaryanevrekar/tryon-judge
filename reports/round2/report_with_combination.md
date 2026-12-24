# TryOn-Judge v2: test results

"Positive" is a faulty image: precision = of the images called faulty, how many are; recall = of the faulty images, how many
were caught. Accuracy has a Wilson 95 % interval; the rest have bootstrap intervals that resample whole photos, because
frames made from the same photo are not independent. An answer that can not be read counts as wrong.

## Real photos, unseen sources

600 images, 368 faulty.

| System | Accuracy (95 % range) | Precision | Recall | F1 (95 % range) | Good images rejected | Faults missed | Defects macro-F1 | Box found (IoU ≥ 0.5) |
|---|---|---|---|---|---|---|---|---|
| TryOn-Judge v2 | 75.2 (71.6–78.5) | 73.2 | 94.0 | 82.3 (79.4–85.3) | 127/232 | 22/368 | 74.5 | 94.0 |
| Judge and CNNs combined | 72.5 (68.8–75.9) | 70.3 | 95.4 | 81.0 (77.9–84.1) | 148/232 | 17/368 | 73.9 | 93.5 |
| CNN, v1 recipe and data | 61.7 (57.7–65.5) | 61.8 | 98.4 | 75.9 (72.8–78.9) | 224/232 | 6/368 | 36.5 | none |
| CNN, same data, 224 px | 71.3 (67.6–74.8) | 70.1 | 92.9 | 79.9 (76.9–83.1) | 146/232 | 26/368 | 60.7 | none |
| CNN, same data, 384 px | 71.2 (67.4–74.6) | 69.5 | 94.6 | 80.1 (77.2–83.0) | 153/232 | 20/368 | 63.9 | none |

Accuracy / precision / recall / F1 by product:

| System | bracelet | ring |
|---|---|---|
| TryOn-Judge v2 | 68.7 / 68.0 / 92.4 / 78.3 (n=300) | 81.7 / 78.9 / 95.7 / 86.5 (n=300) |
| Judge and CNNs combined | 68.0 / 67.1 / 94.0 / 78.3 (n=300) | 77.0 / 73.9 / 96.7 / 83.8 (n=300) |
| CNN, v1 recipe and data | 60.7 / 61.1 / 98.9 / 75.5 (n=300) | 62.7 / 62.5 / 97.8 / 76.3 (n=300) |
| CNN, same data, 224 px | 68.0 / 67.1 / 94.0 / 78.3 (n=300) | 74.7 / 73.5 / 91.8 / 81.6 (n=300) |
| CNN, same data, 384 px | 67.0 / 66.2 / 94.6 / 77.9 (n=300) | 75.3 / 73.1 / 94.6 / 82.5 (n=300) |

Precision / recall / F1 by defect:

| System | floating_offset | wrong_scale | wrong_rotation | missing_occlusion |
|---|---|---|---|---|
| TryOn-Judge v2 | 69.6 / 72.4 / 71.0 | 85.8 / 92.4 / 89.0 | 26.4 / 68.4 / 38.1 | 100.0 / 100.0 / 100.0 |
| Judge and CNNs combined | 65.5 / 73.7 / 69.3 | 85.2 / 92.4 / 88.6 | 25.7 / 69.2 / 37.5 | 100.0 / 100.0 / 100.0 |
| CNN, v1 recipe and data | 28.3 / 35.5 / 31.5 | 22.2 / 75.4 / 34.3 | 23.4 / 84.6 / 36.7 | 35.2 / 57.4 / 43.7 |
| CNN, same data, 224 px | 43.7 / 72.4 / 54.5 | 49.7 / 67.8 / 57.3 | 30.3 / 65.8 / 41.5 | 97.8 / 82.4 / 89.4 |
| CNN, same data, 384 px | 43.1 / 80.3 / 56.1 | 58.7 / 71.2 / 64.4 | 27.5 / 72.6 / 39.9 | 98.0 / 92.6 / 95.2 |

Judge against Judge and CNNs combined: McNemar p = 0.0052.
Judge against CNN, v1 recipe and data: McNemar p = 1.7e-13.
Judge against CNN, same data, 224 px: McNemar p = 0.013.
Judge against CNN, same data, 384 px: McNemar p = 0.011.

## Real photos, unseen people

1750 images, 948 faulty.

| System | Accuracy (95 % range) | Precision | Recall | F1 (95 % range) | Good images rejected | Faults missed | Defects macro-F1 | Box found (IoU ≥ 0.5) |
|---|---|---|---|---|---|---|---|---|
| TryOn-Judge v2 | 97.9 (97.1–98.5) | 97.9 | 98.2 | 98.1 (97.3–98.7) | 20/802 | 17/948 | 97.7 | 98.2 |
| Judge and CNNs combined | 98.2 (97.5–98.7) | 97.5 | 99.3 | 98.4 (97.7–98.9) | 24/802 | 7/948 | 97.9 | 98.2 |
| CNN, v1 recipe and data | 54.1 (51.8–56.4) | 54.2 | 98.8 | 70.0 (68.0–71.9) | 792/802 | 11/948 | 27.6 | none |
| CNN, same data, 224 px | 97.8 (97.0–98.4) | 97.5 | 98.5 | 98.0 (97.3–98.6) | 24/802 | 14/948 | 95.7 | none |
| CNN, same data, 384 px | 97.9 (97.2–98.5) | 97.2 | 99.1 | 98.1 (97.3–98.8) | 27/802 | 9/948 | 96.4 | none |

Accuracy / precision / recall / F1 by product:

| System | bindi | bracelet | earring | maang_tikka | necklace | nose_pin | ring |
|---|---|---|---|---|---|---|---|
| TryOn-Judge v2 | 99.2 / 99.1 / 99.1 / 99.1 (n=250) | 97.2 / 98.1 / 97.5 / 97.8 (n=250) | 96.0 / 94.8 / 96.5 / 95.7 (n=250) | 98.8 / 97.8 / 100.0 / 98.9 (n=250) | 98.4 / 98.7 / 98.7 / 98.7 (n=250) | 98.0 / 97.5 / 98.3 / 97.9 (n=250) | 97.6 / 98.7 / 97.4 / 98.0 (n=250) |
| Judge and CNNs combined | 99.6 / 99.2 / 100.0 / 99.6 (n=250) | 98.0 / 98.1 / 98.8 / 98.4 (n=250) | 97.6 / 95.0 / 100.0 / 97.4 (n=250) | 98.8 / 97.8 / 100.0 / 98.9 (n=250) | 98.0 / 97.5 / 99.4 / 98.4 (n=250) | 97.6 / 95.9 / 99.1 / 97.5 (n=250) | 98.0 / 98.7 / 98.0 / 98.4 (n=250) |
| CNN, v1 recipe and data | 46.8 / 46.8 / 100.0 / 63.8 (n=250) | 64.0 / 64.0 / 100.0 / 78.0 (n=250) | 45.6 / 45.6 / 100.0 / 62.6 (n=250) | 53.2 / 53.2 / 100.0 / 69.5 (n=250) | 61.6 / 61.6 / 100.0 / 76.2 (n=250) | 45.6 / 46.1 / 96.6 / 62.4 (n=250) | 62.0 / 62.4 / 95.4 / 75.5 (n=250) |
| CNN, same data, 224 px | 99.2 / 99.1 / 99.1 / 99.1 (n=250) | 98.0 / 98.1 / 98.8 / 98.4 (n=250) | 96.0 / 93.3 / 98.2 / 95.7 (n=250) | 99.2 / 99.2 / 99.2 / 99.2 (n=250) | 98.0 / 98.1 / 98.7 / 98.4 (n=250) | 97.6 / 95.9 / 99.1 / 97.5 (n=250) | 96.8 / 98.0 / 96.7 / 97.4 (n=250) |
| CNN, same data, 384 px | 98.8 / 98.3 / 99.1 / 98.7 (n=250) | 98.8 / 99.4 / 98.8 / 99.1 (n=250) | 95.6 / 91.9 / 99.1 / 95.4 (n=250) | 99.2 / 98.5 / 100.0 / 99.3 (n=250) | 98.0 / 96.9 / 100.0 / 98.4 (n=250) | 97.6 / 95.9 / 99.1 / 97.5 (n=250) | 97.6 / 98.7 / 97.4 / 98.0 (n=250) |

Precision / recall / F1 by defect:

| System | floating_offset | wrong_scale | wrong_rotation | missing_occlusion |
|---|---|---|---|---|
| TryOn-Judge v2 | 97.1 / 91.6 / 94.3 | 97.1 / 98.2 / 97.6 | 98.0 / 99.7 / 98.8 | 100.0 / 100.0 / 100.0 |
| Judge and CNNs combined | 96.1 / 93.9 / 95.0 | 97.4 / 98.2 / 97.8 | 98.0 / 99.7 / 98.8 | 100.0 / 100.0 / 100.0 |
| CNN, v1 recipe and data | 21.8 / 32.7 / 26.2 | 19.5 / 79.6 / 31.3 | 18.9 / 69.6 / 29.7 | 16.1 / 42.8 / 23.4 |
| CNN, same data, 224 px | 94.9 / 93.2 / 94.1 | 93.9 / 90.8 / 92.3 | 96.9 / 97.3 / 97.1 | 100.0 / 98.3 / 99.1 |
| CNN, same data, 384 px | 93.0 / 95.7 / 94.3 | 96.0 / 91.7 / 93.8 | 97.3 / 98.0 / 97.6 | 100.0 / 99.4 / 99.7 |

Judge against Judge and CNNs combined: McNemar p = 0.24.
Judge against CNN, v1 recipe and data: McNemar p = 1.6e-206.
Judge against CNN, same data, 224 px: McNemar p = 1.
Judge against CNN, same data, 384 px: McNemar p = 1.

## v1's 280 drawn frames

280 images, 178 faulty.

| System | Accuracy (95 % range) | Precision | Recall | F1 (95 % range) | Good images rejected | Faults missed | Defects macro-F1 | Box found (IoU ≥ 0.5) |
|---|---|---|---|---|---|---|---|---|
| TryOn-Judge v2 | 97.1 (94.5–98.5) | 99.4 | 96.1 | 97.7 (96.0–99.2) | 1/102 | 7/178 | 92.9 | 96.1 |
| Judge and CNNs combined | 97.5 (94.9–98.8) | 99.4 | 96.6 | 98.0 (96.4–99.4) | 1/102 | 6/178 | 93.1 | 96.1 |
| CNN, v1 recipe and data | 91.1 (87.2–93.9) | 95.8 | 89.9 | 92.8 (89.7–95.1) | 7/102 | 18/178 | 76.2 | none |
| CNN, same data, 224 px | 91.4 (87.6–94.2) | 99.4 | 87.1 | 92.8 (89.8–95.6) | 1/102 | 23/178 | 81.9 | none |
| CNN, same data, 384 px | 95.4 (92.2–97.3) | 98.2 | 94.4 | 96.3 (94.2–98.1) | 3/102 | 10/178 | 86.9 | none |

Accuracy / precision / recall / F1 by product:

| System | earring | ring |
|---|---|---|
| TryOn-Judge v2 | 94.1 / 98.3 / 91.9 / 95.0 (n=101) | 98.9 / 100.0 / 98.3 / 99.1 (n=179) |
| Judge and CNNs combined | 94.1 / 98.3 / 91.9 / 95.0 (n=101) | 99.4 / 100.0 / 99.1 / 99.6 (n=179) |
| CNN, v1 recipe and data | 85.1 / 89.8 / 85.5 / 87.6 (n=101) | 94.4 / 99.1 / 92.2 / 95.5 (n=179) |
| CNN, same data, 224 px | 83.2 / 97.9 / 74.2 / 84.4 (n=101) | 96.1 / 100.0 / 94.0 / 96.9 (n=179) |
| CNN, same data, 384 px | 89.1 / 94.7 / 87.1 / 90.8 (n=101) | 98.9 / 100.0 / 98.3 / 99.1 (n=179) |

Precision / recall / F1 by defect:

| System | floating_offset | wrong_scale | wrong_rotation | missing_occlusion |
|---|---|---|---|---|
| TryOn-Judge v2 | 96.8 / 83.6 / 89.7 | 96.4 / 93.0 / 94.6 | 94.7 / 98.2 / 96.4 | 91.8 / 90.0 / 90.9 |
| Judge and CNNs combined | 96.9 / 84.9 / 90.5 | 96.4 / 93.0 / 94.6 | 94.7 / 98.2 / 96.4 | 91.8 / 90.0 / 90.9 |
| CNN, v1 recipe and data | 93.5 / 79.5 / 85.9 | 59.4 / 71.9 / 65.1 | 72.7 / 87.3 / 79.3 | 68.3 / 82.0 / 74.5 |
| CNN, same data, 224 px | 95.1 / 79.5 / 86.6 | 81.0 / 59.6 / 68.7 | 96.2 / 90.9 / 93.5 | 84.1 / 74.0 / 78.7 |
| CNN, same data, 384 px | 94.2 / 89.0 / 91.5 | 88.2 / 78.9 / 83.3 | 96.0 / 87.3 / 91.4 | 76.8 / 86.0 / 81.1 |

Judge against Judge and CNNs combined: McNemar p = 1.
Judge against CNN, v1 recipe and data: McNemar p = 0.0015.
Judge against CNN, same data, 224 px: McNemar p = 0.00086.
Judge against CNN, same data, 384 px: McNemar p = 0.18.
