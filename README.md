<div align="center">

# 💎 TryOn-Judge

### Try jewellery on live in your browser, and let a small model judge the result

[![tests](https://github.com/aishwaryanevrekar/tryon-judge/actions/workflows/tests.yml/badge.svg)](https://github.com/aishwaryanevrekar/tryon-judge/actions/workflows/tests.yml)
[![code: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![three.js](https://img.shields.io/badge/3D-three.js-black)
![MediaPipe](https://img.shields.io/badge/tracking-MediaPipe-0097a7)
[![stars](https://img.shields.io/github/stars/aishwaryanevrekar/tryon-judge?style=social)](https://github.com/aishwaryanevrekar/tryon-judge/stargazers)

![Jhumka, kundan choker, meenakari kada, halo ring and matha patti turning in 3D](docs/images/hero.gif)

[**Quick start**](#-quick-start) · [**Jewellery**](#-the-jewellery-box) · [**How it works**](#-how-the-try-on-works) · [**The judge**](#the-judge) · [**Results**](#results)

</div>

## ✨ What you get

| | |
|---|---|
| 🎥 **Live camera try-on** | Rings, bracelets, earrings, necklaces, nose pins, bindis and maang tikkas, one at a time or as a full set |
| 🪷 **32 original 3D designs** | Jhumkas, chandbalis, kundan choker, temple coins, rani haar, mangalsutra, meenakari kada, matha patti and more |
| 🖐️ **Realistic covering** | Fingers, face, raised hands and hair hide what should be hidden |
| 👂 **Our own earlobe model** | Median miss 2.3 mm on front-facing ears of unseen people ([details](#-how-the-try-on-works)) |
| 🔒 **Private** | Tracking and drawing run in your browser; the camera picture stays on your computer |
| ⚖️ **A judge** | A fine-tuned Qwen3.5-2B that says whether a try-on picture sits right, and why not |

## 🚀 Quick start

```bash
git clone https://github.com/aishwaryanevrekar/tryon-judge.git
cd tryon-judge
uv run web.py          # opens the try-on; allow the camera
```

You need [uv](https://docs.astral.sh/uv/) and a webcam. The tracking models download on the first run. **Ask the judge** also needs the trained
adapter, which is not published; everything else works without it.

## 💍 The jewellery box

![All 32 designs: necklaces, earrings, rings, bracelets, maang tikkas, nose pins and bindis](docs/images/catalogue.png)

Every piece is built from simple shapes in [web/index.html](web/index.html). They are original designs in familiar styles, not copies of any
shop's products. Switch between gold, silver, rose gold and black, and ruby, emerald, sapphire, diamond or no stone.

## 🧠 How the try-on works

```mermaid
flowchart LR
    A[Camera frame] --> B[Hand, face and shoulder points]
    A --> C[Hair and skin outline]
    A --> D[Earlobe model]
    B --> E[Place, size and turn each 3D piece]
    C --> E
    D --> E
    E --> F[Hide what is behind fingers, face, hands and hair]
    F --> G[Picture on screen]
```

* **Tracking:** MediaPipe models on the graphics chip, smoothed with a One Euro filter. In a test with a recorded camera feed in Chrome on an
  M4 Mac it ran at about 30 frames a second on face pieces and 40 on hands.
* **Earlobes:** a MobileNetV4 model ([ear/train_ear.py](ear/train_ear.py)) corrects the position. On 27 front-facing ears of people it had not
  seen, its median miss was 2.3 mm against 9.4 mm for the old fixed offset (marks made by one reader; millimetres assume a face 140 mm wide).
  Its weights and the marks are not in this repository; without them the page uses a fixed offset.
* **Fit:** the necklace follows the shoulders and stays below the jaw, the bracelet fits itself to the wrist's outline when it can find the edges,
  and a ring shows only its band when the palm faces the camera.
* **Debug view:** tick **Show tracked points** to see the points and the frame rate.

**Not yet good:** neck and wrist have no trained model of their own, nose pin positions are estimates, and the judge learned from flat drawn
jewellery, so **its verdicts on these 3D pieces are not reliable**.

## The judge

A small vision-language model that looks at a try-on picture, says pass or fail, names the fault and boxes it.

### What it returns

```json
{"verdict": "fail", "defects": ["floating_offset", "missing_occlusion"], "bbox": [543, 354, 647, 426],
 "reason": "The ring is 1.0 finger-widths away from the finger (floating); the back of the band is drawn over the finger."}
```

(An example of the training target.) `bbox` is on a 0 to 1000 grid and is `null` for a pass.

| Fault | What it means |
|---|---|
| `floating_offset` | The item is not where it belongs |
| `wrong_scale` | Too big or too small |
| `wrong_rotation` | Tilted the wrong way |
| `missing_occlusion` | A part that should be hidden, such as the back of a ring, is showing |

![Drawn pictures with their labels and boxes](docs/samples_grid.png)

*Examples from the round 1 generator, which draws the whole scene. The real photos are not in this repository.*

### How the judge was trained

1. **Photos.** Hands, ears, necks and faces from [11K Hands](https://sites.google.com/view/11khands), [HaGRID](https://github.com/hukenovs/hagrid)
   and [Open Images](https://storage.googleapis.com/openimages/web/index.html), each with the point where the jewellery belongs ([synth/pools.py](synth/pools.py)).
2. **Pictures with known faults.** The code draws an item on the photo, correctly or with a chosen fault, so every label and box is known
   without hand labelling ([synth/real.py](synth/real.py)).
3. **Training.** A LoRA on `unsloth/Qwen3.5-2B`, using 17,500 pictures made from photos and 6,000 fully drawn ones. The model writes down
   position, size, tilt and layering before it gives the verdict.
4. **Testing.** No person or photo is shared between training and test. Each test set was scored once, against CNNs trained on the same data.

## Results

Round 2, 23 December 2026. Pass/fail accuracy in percent, with 95 % Wilson ranges in brackets. Full tables: [reports/round2](reports/round2/report.md).

| Test set | Pictures | TryOn-Judge | CNN, 224 px | CNN, 384 px | CNN, round 1 recipe |
|---|---|---|---|---|---|
| Round 1's drawn pictures | 280 | **97.1** | 91.4 | 95.4 | 91.1 |
| Real photos, new people, same photo sources | 1,750 | 97.9 (97.1-98.5) | 97.8 | 97.9 | 54.1 |
| Real photos, new source, rings and bracelets only | 600 | **75.2** (71.6-78.5) | 71.3 | 71.2 | 61.7 |

On the new source the judge beats both CNNs (McNemar p = 0.013 and 0.011). On new people from familiar sources it only ties them, and on the
drawn pictures its lead over the 384 px CNN is not statistically clear (p = 0.18). The box is right (IoU of at least 0.5) for 98.2 % of faulty
pictures with new people and 94.0 % on the new source. Combining the judge with the CNNs did not help.

<details>
<summary><b>By product (new people)</b></summary>

| Product (250 pictures each, new people) | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Bindi | 99.2 | 99.1 | 99.1 | 99.1 |
| Maang tikka | 98.8 | 97.8 | 100.0 | 98.9 |
| Necklace, including mangalsutra | 98.4 | 98.7 | 98.7 | 98.7 |
| Nose pin | 98.0 | 97.5 | 98.3 | 97.9 |
| Ring | 97.6 | 98.7 | 97.4 | 98.0 |
| Bracelet | 97.2 | 98.1 | 97.5 | 97.8 |
| Earring | 96.0 | 94.8 | 96.5 | 95.7 |

</details>

## Where it fails

On the new photo source it catches 346 of 368 faulty pictures, but **wrongly rejects 127 of 232 good ones**, mostly as "tilted". Bracelets are
worst, at 68.7 % accuracy. The likely cause is that 4,323 of the 4,363 ring and bracelet training photos show the finger or wrist within
30 degrees of vertical:

| Angle of the finger or wrist from vertical | Good rings rejected | Good bracelets rejected |
|---|---|---|
| Under 30 degrees | 4 of 40 | 4 of 25 |
| 30 to 60 degrees | 18 of 37 | 32 of 45 |
| Over 60 degrees | 25 of 39 | 44 of 46 |

**Next:** ring and bracelet training photos are now turned by random angles. The model has not been retrained yet, so whether this fixes it is unknown.

## Judge a picture

```bash
uv run demo.py                 # opens a page: put jewellery on your own photo, or judge a finished try-on picture
uv run demo.py picture.jpg     # prints the verdict and saves picture_judged.jpg
```

This demo needs the trained adapter in `model/lora`, **which is not published**, so it will not run from a fresh clone. It downloads the base
model once (about 4.5 GB), and pictures stay on your computer.

To run something without the adapter, the [drawn-picture pipeline](docs/drawn_pipeline.md) makes data, trains a CNN baseline and has a Colab
notebook for the LoRA. The tests need no model downloads: `pip install torch torchvision -r requirements-dev.txt && pytest`.

## Limits of the judge

* The jewellery is drawn by one renderer. Real try-on apps can fail in other ways, such as lighting or jitter.
* There is no test set labelled by people.
* The new-source test covers only rings and bracelets.
* The box covers the whole item, not just the faulty pixels.

## Repository

| Folder | What is in it |
|---|---|
| `synth/` | Photo pools and the picture generator |
| `train/`, `hf_jobs/` | Training, and the scripts that run it on Hugging Face Jobs |
| `baseline/` | CNN baselines |
| `eval/`, `core/` | Metrics, reports, the output format |
| `web.py`, `web/` | Live try-on in the browser |
| `ear/` | The earlobe model's training script |
| `demo.py`, `app.py` | Judging demo, and a simpler Gradio app |
| `reports/`, `docs/` | Results, [every job with its cost](docs/run_log.md), [round 1](reports/round1/report.md) |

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

## Licence and credits

Code: MIT, © 2026 Aishwarya Nevrekar ([CITATION.cff](CITATION.cff)). Each photo source has its own terms: 11K Hands is for reasonable academic
fair use, HaGRID uses a variant of CC BY-SA 4.0, and Open Images lists its photos as CC BY 2.0 and its annotations as CC BY 4.0. The base model
keeps its own licence.

---

<div align="center">

If this is useful or interesting, a ⭐ helps other people find it.

</div>
