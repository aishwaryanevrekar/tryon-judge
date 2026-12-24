"""Teach a small model where the earlobe is, from hand-marked points. Runs on a laptop.

    uv run --no-project --python 3.11 --with torch --with torchvision --with timm --with onnx --with numpy --with pillow \
        python ear/train_ear.py --pool PATH_TO_POOL

The model sees a square crop near an ear and returns the lobe position in that crop and whether there is an ear at all.
Positives: earring crops whose lobe point was marked by hand (Open Images, CC BY 2.0), side on; and front-facing faces
(HaGRID) with the lobe marked by eye for this project, kept in model/ear/front_marks.json (not published: it names photos).
Negatives: nose and hand crops, and front-facing ears that hair covers.
"""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch import nn

SIZE = 160
BACKBONE = "mobilenetv4_conv_small.e2400_r224_in1k"
SKIP = ("hagrid_0022f4dc-820",)   # possibly a child
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load(pool):
    rows = json.loads((pool / "pool_all.json").read_text())
    rows = [r for r in rows if not any(s in r["file"] for s in SKIP)]
    ears = [dict(r, image=Image.open(pool / "img" / r["file"]).convert("RGB")) for r in rows
            if r["kind"] == "earring" and r.get("anchor_by") == "hand"]
    rng = random.Random(0)
    other = [r for r in rows if r["kind"] in ("nose_pin", "bracelet", "ring") and r["split"] == "train"]
    others = [dict(r, image=Image.open(pool / "img" / r["file"]).convert("RGB")) for r in rng.sample(other, 250)]
    return ears, others


def load_front(path, pool):
    """Front-facing ears, split by person: one in five is held back for the test."""
    images, train, test = {}, [], []
    for e in json.loads(path.read_text()):
        if e["file"] not in images:
            images[e["file"]] = Image.open(pool / "img" / e["file"]).convert("RGB")
        row = dict(e, image=images[e["file"]], crop=0.7 * e["faceW"], anchor=e["lobe"] or e["centre"])
        (test if int(hashlib.sha1(e["person"].encode()).hexdigest(), 16) % 5 == 0 else train).append(row)
    return train, test


@torch.no_grad()
def front_score(model, rows, device):
    """On front-facing ears, cropped round the page's guess as the page does: error in mm (face width taken as 140 mm)."""
    model.eval()
    seen = [r for r in rows if r["lobe"]]
    x = torch.stack([sample(dict(r, anchor=r["guess"]), 1, random.Random(0), False)[0] for r in seen])
    out = torch.cat([model(x[i:i + 64].to(device)).cpu() for i in range(0, len(x), 64)])
    where = torch.tensor([[(r["lobe"][k] - r["guess"][k]) / r["crop"] + 0.5 for k in (0, 1)] for r in seen])
    mm = lambda d: (d.norm(dim=1) * 0.7 * 140)
    return mm(out[:, :2] - where), mm(where - 0.5), (out[:, 2] > 0).float().mean().item()


def sample(row, present, rng, augment):
    """One crop and its answer (x, y in 0..1, present). The crop is turned, squeezed (a head seen from the front) and shifted."""
    image = row["image"]
    side = row.get("crop", min(image.size) * 0.65) * (rng.uniform(0.7, 1.3) if augment else 1.0)
    angle = math.radians(rng.uniform(-25, 25)) if augment else 0.0
    squeeze = rng.uniform(0.75 if "crop" in row else 0.45, 1.0) if augment else 1.0
    flip = augment and rng.random() < 0.5
    u, v = (rng.uniform(0.22, 0.78), rng.uniform(0.22, 0.78)) if augment else ((0.5, 0.5) if "guess" in row else (0.5 + rng.uniform(-0.2, 0.2), 0.5 + rng.uniform(-0.2, 0.2)))
    ax, ay = row["anchor"]
    # output pixel -> source pixel: source = anchor + R * scale * (output - where the anchor should land)
    scale = side / SIZE
    a, b = math.cos(angle) * scale / squeeze * (-1 if flip else 1), -math.sin(angle) * scale
    d, e = math.sin(angle) * scale / squeeze * (-1 if flip else 1), math.cos(angle) * scale
    ox, oy = u * SIZE, v * SIZE
    matrix = (a, b, ax - a * ox - b * oy, d, e, ay - d * ox - e * oy)
    crop = image.transform((SIZE, SIZE), Image.AFFINE, matrix, resample=Image.BILINEAR, fillcolor=(rng.randrange(256),) * 3 if augment else (127, 127, 127))
    if augment:
        for enhance in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            crop = enhance(crop).enhance(rng.uniform(0.6, 1.4))
        if rng.random() < 0.3:
            crop = crop.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 2.0)))
    x = (torch.from_numpy(np.asarray(crop, dtype=np.float32) / 255).permute(2, 0, 1) - MEAN) / STD
    return x, torch.tensor([u, v, float(present)])


class EarNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.net = timm.create_model(BACKBONE, pretrained=pretrained, features_only=True, out_indices=(4,))
        channels = self.net.feature_info.channels()[-1]
        self.head = nn.Sequential(nn.Conv2d(channels, 32, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.Flatten(),
                                  nn.Linear(32 * 25, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 3))

    def forward(self, x):
        out = self.head(self.net(x)[0])
        return torch.cat([torch.sigmoid(out[:, :2]), out[:, 2:]], 1)   # x, y, presence logit


def batch(items, rng, augment):
    xs, ys = zip(*(sample(row, present, rng, augment) for row, present in items))
    return torch.stack(xs), torch.stack(ys)


@torch.no_grad()
def score(model, ears, others, device, seed):
    """Median and 90th percentile lobe error as a share of the crop side, and how often presence is right."""
    model.eval()
    rng = random.Random(seed)
    x, y = batch([(r, 1) for r in ears] * 4 + [(r, 0) for r in others] * 2, rng, False)
    out = torch.cat([model(x[i:i + 64].to(device)).cpu() for i in range(0, len(x), 64)])
    ear = y[:, 2] == 1
    error = (out[ear, :2] - y[ear, :2]).norm(dim=1)
    middle = (y[ear, :2] - 0.5).norm(dim=1)   # what "just guess the middle of the crop" would score
    right = ((out[:, 2] > 0) == ear).float().mean()
    return error.median().item(), error.quantile(0.9).item(), middle.median().item(), right.item()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("model/ear/ear.onnx"))
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    torch.manual_seed(0)
    rng = random.Random(1)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ears, others = load(args.pool)
    split = lambda name: [r for r in ears if r["split"] == name]
    train, val, test = split("train"), split("val"), split("test_seen")
    negatives, held_back = others[:200], others[200:]
    front_train, front_test = load_front(args.out.parent / "front_marks.json", args.pool)
    front_ears, front_hidden = [r for r in front_train if r["lobe"]], [r for r in front_train if not r["lobe"]]
    print(f"front: {len(front_ears)} train ears, {len(front_hidden)} hidden, {sum(bool(r['lobe']) for r in front_test)} test ears", flush=True)
    print(f"{len(train)} train, {len(val)} val, {len(test)} test earlobes, device {device}", flush=True)

    model = EarNet().to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    steps = args.epochs * 30
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, total_steps=steps, pct_start=0.15)
    best, best_state = 9.0, None
    for epoch in range(args.epochs):
        model.train()
        for _ in range(30):
            items = [(rng.choice(train), 1) for _ in range(20)] + [(rng.choice(front_ears), 1) for _ in range(30)]
            items += [(rng.choice(negatives), 0) for _ in range(8)] + [(rng.choice(front_hidden), 0) for _ in range(6)]
            x, y = batch(items, rng, True)
            out, y = model(x.to(device)), y.to(device)
            ear = y[:, 2] == 1
            loss = 20 * nn.functional.smooth_l1_loss(out[ear, :2], y[ear, :2], beta=0.05) + nn.functional.binary_cross_entropy_with_logits(out[:, 2], y[:, 2])
            optimiser.zero_grad(); loss.backward(); optimiser.step(); schedule.step()
        if epoch % 5 == 4 or epoch == args.epochs - 1:
            med, p90, middle, right = score(model, val, held_back, device, 7)
            print(f"epoch {epoch + 1}: val median {med:.3f}, 90% under {p90:.3f}, presence right {right:.1%}", flush=True)
            front_mm = front_score(model, front_train, device)[0].median().item()
            if med + front_mm / 100 < best:
                best, best_state = med + front_mm / 100, {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    med, p90, middle, right = score(model.to(device), test, held_back, device, 11)
    print(f"TEST ({len(test)} unseen people): median error {med:.3f} of the crop, 90% under {p90:.3f}; "
          f"guessing the middle gives {middle:.3f}; presence right {right:.1%}")
    model_mm, guess_mm, found = front_score(model, front_test, device)
    print(f"FRONT TEST ({len(model_mm)} ears of unseen people): median miss {model_mm.median():.1f} mm (old guess {guess_mm.median():.1f} mm), "
          f"90% within {model_mm.quantile(0.9):.1f} mm (old guess {guess_mm.quantile(0.9):.1f} mm), ear recognised {found:.0%}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model.cpu().eval(), torch.zeros(1, 3, SIZE, SIZE), str(args.out), input_names=["image"],
                      output_names=["lobe"], dynamic_axes={"image": {0: "n"}, "lobe": {0: "n"}}, opset_version=17, dynamo=False)
    print(f"saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
