# Run log

Hugging Face Jobs, account aishwaryanevrekar. Costs are run time multiplied by the hourly price, so they are estimates and not a bill.
Total since 22 December 2026: about $6.25 of the $18.50 limit. The total includes about $0.28 for other projects' jobs, which are paused.

| Job | What it did | Hardware | Ran for | Cost | Outcome |
|---|---|---|---|---|---|
| 6b2a4fe9b24e6835cb5f52c5 | Round 1: base model, LoRA and CNN on drawn pictures | l4x1 | 67.8 min | $0.90 | Judge 86.8 %, CNN 91.4 % |
| 6b2be2adb24e6835cb61c16f | Round 2 short trial | a10g-small | 3.4 min | $0.06 | Failed, fixed |
| 6b2bef311ba84414f28cb485 | Drew the trial pictures | cpu-upgrade | 1.2 min | under $0.01 | Done |
| 6b2bef341ba84414f28cb489 | Drew the full picture set | cpu-upgrade | 23.7 min | $0.01 | Done |
| 6b2bef97b24e6835cb61d59f | Round 2 short trial | a10g-small | 17.1 min | $0.29 | Every step worked |
| 6b2bf5041ba84414f28cba87 | Round 2 full run, first try | rtx-pro-6000 | about 44 min | $2.02 | Cancelled: CNN scoring got stuck, fixed |
| 6b2bffd01ba84414f28cc6ff | Round 2 full run (v2-full2) | rtx-pro-6000 | 58.4 min | $2.68 | Completed, scores below |
| 6b2d5f1eb24e6835cb64eaf4 | Drew the round 2 trial pictures with turned hands | cpu-upgrade | 1.2 min | under $0.01 | Done |
| 6b2d5f971ba84414f28f9102 | Drew the full picture set with turned hands (frames_round2.tar) | cpu-upgrade | 25.8 min | $0.01 | Done, not trained yet |

## Round 2 scores (run v2-full2)

Validation, 1,659 pictures: judge 97.7, CNN 224 px 95.1, CNN 384 px 97.2, round 1 recipe 67.2.

| Test set | Pictures | TryOn-Judge | CNN, 224 px | CNN, 384 px | CNN, round 1 recipe |
|---|---|---|---|---|---|
| Round 1's drawn pictures | 280 | **97.1** | 91.4 | 95.4 | 91.1 |
| Real photos, new people, same photo sources | 1,750 | 97.9 (97.1-98.5) | 97.8 | 97.9 | 54.1 |
| Real photos, new source, rings and bracelets only | 600 | **75.2** (71.6-78.5) | 71.3 | 71.2 | 61.7 |

Pass/fail accuracy in percent, with 95 % Wilson ranges in brackets.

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

Training: 5,572 steps in 37.8 minutes. Full tables: [reports/round2](../reports/round2/report.md).
