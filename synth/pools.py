"""Real-photo pools for the seven jewellery products, with the anchor of each photo.

    python -m synth.pools --src <downloads> --out data/pool

Sources (a source marked * never appears in training for that product; people are never shared between splits):

    ring, bracelet         11K Hands, HaGRID   -> train / val / test_seen
                           Open Images hands * -> test_unseen
    earring                Open Images ears    -> train / val from its train split, test_seen from its val and test splits
                           (never a photo that is used for hands)
    necklace, nose pin,    HaGRID              -> train / val / test_seen (HaGRID's own split by person)
    bindi, maang tikka
    Only rings and bracelets have a second source, so only they have a test_unseen.

HaGRID's people are adult volunteers. CelebA (with its mask versions) and iBUG Ears are deliberately not used, because they are
photos of public figures and the frames would show them altered. ``exclude.txt`` lists the photos taken out after looking at every
Open Images crop: children, wrong anchors, sleeves over the wrist, jewellery already worn there.

Anchors: hand key points come with 11K Hands (RTMPose) and HaGRID (MediaPipe); Open Images hands go through MediaPipe; ear
lobes come from Open Images' hand-drawn ear boxes; necks from MediaPipe's person segmentation; nostril, brows and
hairline from MediaPipe's face mesh and segmentation. 11K Hands photos marked as showing jewellery are left out.

``pool.json``: list of {file, kind, split, source, person, anchor, axis, width}; ``axis`` points along the finger, from
wrist to elbow, or down; ``width`` is the finger, wrist, lobe or neck width in pixels of the saved crop.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

SIDE = {"ring": 11.0, "earring": 8.0, "bracelet": 4.6, "necklace": 3.6, "nose_pin": 7.5, "bindi": 7.0, "maang_tikka": 7.0}  # saved crop side, in anchor widths
MIN_WIDTH = {"ring": 24, "earring": 16, "bracelet": 70, "necklace": 80, "nose_pin": 22, "bindi": 28, "maang_tikka": 28}    # in source pixels
EDGE = {"ring": 0.9, "earring": 0.9, "bracelet": 0.62, "necklace": 0.8, "nose_pin": 0.9, "bindi": 0.9, "maang_tikka": 0.9}
MAX_PX = 900


def frac(s: str) -> float:
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def seen_split(person: str) -> str:
    f = frac("split:" + person)
    return "train" if f < 0.76 else "val" if f < 0.86 else "test_seen"


class Pool:
    def __init__(self, out: Path):
        self.out, self.rows, self.skipped = out, [], {}
        (out / "img").mkdir(parents=True, exist_ok=True)

    def skip(self, source: str, why: str) -> None:
        self.skipped[f"{source}: {why}"] = self.skipped.get(f"{source}: {why}", 0) + 1

    def add(self, im: Image.Image, kind: str, split: str, source: str, person: str, name: str, a: dict) -> bool:
        w, h = im.size
        ref = float(a["width"])
        ax, ay = map(float, a["anchor"])
        if ref < MIN_WIDTH[kind]:
            self.skip(source, f"{kind} too small")
            return False
        side = int(min(SIDE[kind] * ref, w, h))
        if side < 0.55 * SIDE[kind] * ref:
            self.skip(source, f"{kind} fills the photo")
            return False
        x0 = int(np.clip(ax - side / 2, 0, w - side))
        y0 = int(np.clip(ay - side / 2, 0, h - side))
        if min(ax - x0, x0 + side - ax, ay - y0, y0 + side - ay) < EDGE[kind] * ref:
            self.skip(source, f"{kind} at the photo's edge")
            return False
        s = min(1.0, MAX_PX / side)
        crop = im.convert("RGB").crop((x0, y0, x0 + side, y0 + side))
        if s < 1:
            crop = crop.resize((MAX_PX, MAX_PX), Image.LANCZOS)
        f = f"{kind}_{source}_{name}.jpg"
        crop.save(self.out / "img" / f, quality=92)
        self.rows.append({"file": f, "kind": kind, "split": split, "source": source, "person": f"{source}:{person}",
                          "anchor": [round((ax - x0) * s, 1), round((ay - y0) * s, 1)],
                          "axis": [round(float(v), 4) for v in a["axis"]], "width": round(ref * s, 1)})
        return True


def hand_anchors(k: np.ndarray) -> dict:
    """k: 21 hand key points in pixels (0 wrist, 5/9/13/17 knuckles, 14 ring-finger middle joint)."""
    out = {}
    unit = lambda v: v / (np.linalg.norm(v) + 1e-9)  # noqa: E731
    palm_w, palm_l = np.linalg.norm(k[5] - k[17]), np.linalg.norm(k[9] - k[0])
    if palm_w < 0.55 * palm_l:  # seen from the side: widths can not be trusted
        return out
    seg = k[14] - k[13]
    if np.linalg.norm(seg) > 0.22 * palm_l:  # finger stretched out, not foreshortened
        gap = min(np.linalg.norm(k[9] - k[13]), np.linalg.norm(k[13] - k[17]) * 1.05)
        out["ring"] = {"anchor": k[13] + 0.5 * seg, "axis": unit(seg), "width": 0.85 * gap}
    fore = unit(k[0] - (k[5] + k[9] + k[13] + k[17]) / 4)
    out["bracelet"] = {"anchor": k[0] + 0.22 * palm_l * fore, "axis": fore, "width": 0.72 * palm_w}
    return out


def straight(k: np.ndarray) -> bool:
    """Ring finger stretched out in the picture: its three segments line up and keep natural lengths."""
    a, b, c = k[14] - k[13], k[15] - k[14], k[16] - k[15]
    n = [np.linalg.norm(v) + 1e-9 for v in (a, b, c)]
    return a @ b / n[0] / n[1] > 0.85 and b @ c / n[1] / n[2] > 0.85 and n[1] > 0.4 * n[0] and n[2] > 0.3 * n[0]


def neck_anchor(neck: np.ndarray, blocked: np.ndarray, chin: tuple[float, float], face_w: float) -> dict | None:
    """Base of the neck from a neck mask: the row where the neck starts to widen into the shoulders, with bare
    skin on both sides of the row (hair, hands or collar over the edges would make any necklace look wrong)."""
    cx, cy = chin
    rows = []
    for y in range(int(cy + 0.08 * face_w), min(neck.shape[0], int(cy + 0.75 * face_w))):
        x = int(np.clip(cx, 0, neck.shape[1] - 1))
        r = neck[y]
        if not r[x]:
            continue
        lo = x - int(np.argmin(r[x::-1])) if not r[: x + 1].all() else 0
        hi = x + int(np.argmin(r[x:])) if not r[x:].all() else len(r)
        rows.append((y, lo, hi))
    if len(rows) < 0.12 * face_w:
        return None
    w = np.array([b - a for _, a, b in rows], float)
    wm = np.percentile(w, 15)
    if not 0.45 * face_w < wm < 1.15 * face_w:
        return None
    wide = np.nonzero(w > 1.18 * wm)[0]
    i = int(wide[0]) if len(wide) else len(rows) - 1
    y, a, b = rows[i]
    if y - rows[0][0] < 0.08 * face_w:
        return None
    m = int(0.06 * wm)
    y0, y1 = max(0, y - m), min(neck.shape[0], y + m)
    c = (a + b) / 2
    lo, hi = int(max(0, c - 0.62 * wm)), int(min(neck.shape[1], c + 0.62 * wm))
    if blocked[y0:y1, lo:hi].mean() > 0.04:
        return None
    return {"anchor": [c, float(y)], "axis": [0, 1], "width": float(wm)}


def face_anchors(L: np.ndarray, hair: np.ndarray) -> dict:
    """L: 478 face-mesh points in pixels of the photo; hair: hair mask of the same size.

    The nose pin sits on the nostril wing that faces the camera more, the bindi between the brows, the maang tikka
    where the forehead's centre line meets the hair. Widths: half the nose, and the gap between the inner eye corners."""
    unit = lambda v: v / (np.linalg.norm(v) + 1e-9)  # noqa: E731
    H, W = hair.shape
    down = unit(L[152] - L[10])
    if abs(down[0]) > 0.3:  # head tilted by more than about 17 degrees
        return {}
    out = {}
    half = np.linalg.norm(L[64] - L[294]) / 2
    side = 0 if np.linalg.norm(L[64] - L[4]) > np.linalg.norm(L[294] - L[4]) else 1
    wing = [0.5 * L[64] + 0.5 * L[48], 0.5 * L[294] + 0.5 * L[278]][side]
    other = [L[294], L[64]][side]
    wing = wing + 0.25 * half * unit(other - wing)  # from the wing's outline onto the wing, where a piercing sits
    out["nose_pin"] = {"anchor": wing, "axis": down, "width": half}
    gap = np.linalg.norm(L[133] - L[362])
    at = lambda q: hair[int(np.clip(q[1], 0, H - 1)), int(np.clip(q[0], 0, W - 1))]  # noqa: E731
    b = L[9]
    r = 0.35 * gap
    patch = hair[max(0, int(b[1] - r)):int(b[1] + r), max(0, int(b[0] - r)):int(b[0] + r)]
    if patch.size and patch.mean() < 0.03:
        out["bindi"] = {"anchor": b, "axis": down, "width": gap}
        for k in np.arange(0.3, 3.2, 0.04):
            q = b - down * k * gap
            if q[1] < 0.6 * gap:
                break
            if at(q):
                above = [at(q - down * j * gap) for j in (0.15, 0.35, 0.6)]
                if k > 1.0 and all(above):
                    out["maang_tikka"] = {"anchor": q, "axis": down, "width": gap}
                break
    return out


# ----------------------------------------------------------------------------- sources
def from_11k(pool: Pool, src: Path, per_person: int) -> None:
    import pyarrow.parquet as pq

    info = {r["imageName"]: r for r in csv.DictReader(open(src / "info/HandInfo.csv"))}
    kp = pq.read_table(src / "hf/11k-Hands-BBox-Keypoint/data/train-00000-of-00001.parquet").to_pandas(
        ignore_metadata=True, integer_object_nulls=True)
    got: dict[str, int] = {}
    row = 0
    for f in sorted((src / "hf/11k-Hands/data").glob("*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=64):
            for rec in batch.to_pylist():
                k, sc = np.stack(kp["keypoints_xy"][row]), np.asarray(kp["keypoint_scores"][row])
                row += 1
                name = rec["image"]["path"]
                i = info.get(name)
                if i is None or i["accessories"] != "0" or i["irregularities"] != "0" or got.get(i["id"], 0) >= per_person:
                    continue
                if frac("pick:" + name) > 0.6 or sc[[0, 5, 9, 13, 14, 17]].min() < 0.38:
                    continue
                im = Image.open(io.BytesIO(rec["image"]["bytes"]))
                n = [pool.add(im, kd, seen_split("11k:" + i["id"]), "11khands", i["id"], name[:-4], a)
                     for kd, a in hand_anchors(k.astype(float)).items()]
                got[i["id"]] = got.get(i["id"], 0) + any(n)


def from_hagrid(pool: Pool, src: Path, models: Path, part: int = 0, parts: int = 1) -> None:
    meta = json.loads((src / "hagrid/meta.json").read_text())
    split = {"train": "train", "val": "val", "test": "test_seen"}
    seg = Segmenter(models)
    for f, m in sorted(meta.items()):
        p = src / f"hagrid/img/{f}.jpg"
        if not p.exists():
            pool.skip("hagrid", "not downloaded")
            continue
        if int(hashlib.sha1(f.encode()).hexdigest(), 16) % parts != part:
            continue
        im = Image.open(p)
        W, H = im.size
        a = hand_anchors(np.asarray(m["lm"], float) * [W, H])
        hands = [np.asarray(h, float) * [W, H] for h in m["all"] if len(h)]
        neck = seg.neck(im, hands)
        a.update({"necklace": neck} if neck else {}, **seg.face_items(im, hands))
        for kd, e in a.items():
            pool.add(im, kd, split[m["split"]], "hagrid", m["user"], f[:12], e)


class Segmenter:
    def __init__(self, models: Path):
        import mediapipe as mp
        from mediapipe.tasks import python as t
        from mediapipe.tasks.python import vision as v

        self.mp = mp
        self.face = v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(
            base_options=t.BaseOptions(model_asset_path=str(models / "face_landmarker.task")), num_faces=2))
        self.seg = v.ImageSegmenter.create_from_options(v.ImageSegmenterOptions(
            base_options=t.BaseOptions(model_asset_path=str(models / "selfie_multiclass_256x256.tflite")), output_category_mask=True))
        self.hands = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
            base_options=t.BaseOptions(model_asset_path=str(models / "hand_landmarker.task")), num_hands=4,
            min_hand_detection_confidence=0.6))

    def _im(self, im):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(im.convert("RGB"))))

    def neck(self, im: Image.Image, hands: list[np.ndarray]) -> dict | None:
        W, H = im.size
        r = self.face.detect(self._im(im))
        if len(r.face_landmarks) != 1:
            return None
        L = np.array([[p.x * W, p.y * H] for p in r.face_landmarks[0]])
        fw = float(np.linalg.norm(L[234] - L[454]))
        cx, cy = L[152]
        nose = (L[1][0] - L[234][0]) / (L[454][0] - L[234][0] + 1e-9)
        if fw < 90 or not 0.3 < nose < 0.7:  # small or turned away
            return None
        s = 1.7 * fw  # segment a square around the neck: the model works at 256 px
        box = [int(cx - s), int(cy - 1.4 * fw), int(cx + s), int(cy - 1.4 * fw + 2 * s)]
        cat = np.asarray(Image.fromarray(np.squeeze(self.seg.segment(self._im(im.convert("RGB").crop(box))).category_mask.numpy_view()).astype(np.uint8)))
        body, hair = cat == 2, cat == 1  # a chain may lie over a collar, but not over hair
        for h in hands:
            p = h - box[:2]
            if (p[:, 0].max() > 0.55 * s and p[:, 0].min() < 1.45 * s and p[:, 1].max() > 1.2 * fw and p[:, 1].min() < 2.6 * fw):
                return None  # a hand near the neck is skin too
        a = neck_anchor(body | (cat == 3), hair, (cx - box[0], cy - box[1]), fw)
        if a is None:
            return None
        return {**a, "anchor": [a["anchor"][0] + box[0], a["anchor"][1] + box[1]]}

    def face_items(self, im: Image.Image, hands: list[np.ndarray] = (), hair: np.ndarray | None = None) -> dict:
        W, H = im.size
        r = self.face.detect(self._im(im))
        if len(r.face_landmarks) != 1:
            return {}
        L = np.array([[p.x * W, p.y * H] for p in r.face_landmarks[0]])
        fw = float(np.linalg.norm(L[234] - L[454]))
        turn = (L[1][0] - L[234][0]) / (L[454][0] - L[234][0] + 1e-9)
        x0, y0, x1, y1 = L[:, 0].min(), L[:, 1].min() - 0.5 * fw, L[:, 0].max(), L[:, 1].max()
        if not 0.25 < turn < 0.75 or any(((h[:, 0] > x0) & (h[:, 0] < x1) & (h[:, 1] > y0) & (h[:, 1] < y1)).any() for h in hands):
            return {}
        if hair is None:
            cx, cy = L[9]
            s = 1.2 * fw
            box = [int(cx - s), int(cy - s), int(cx + s), int(cy + s)]
            cat = np.squeeze(self.seg.segment(self._im(im.convert("RGB").crop(box))).category_mask.numpy_view())
            side = box[2] - box[0]
            full = Image.new("L", im.size, 0)
            full.paste(Image.fromarray(((cat == 1) * 255).astype(np.uint8)).resize((side, side), Image.NEAREST), box[:2])
            hair = np.asarray(full) > 0
        return face_anchors(L, hair)

    def hand(self, im: Image.Image) -> list[np.ndarray]:
        W, H = im.size
        r = self.hands.detect(self._im(im))
        return [np.array([[p.x * W, p.y * H] for p in h]) for h in r.hand_landmarks]


def from_openimages(pool: Pool, src: Path, models: Path) -> None:
    seg = Segmenter(models)
    for p in sorted([*(src / "oi").glob("*.jpg"), *(src / "oi2").glob("*.jpg")]):
        im = Image.open(p).convert("RGB")
        W, H = im.size
        hs = [h for h in seg.hand(im) if h.min() > 0 and (h[:, 0] < W).all() and (h[:, 1] < H).all()]
        if not hs:
            pool.skip("openimages", "no whole hand found")
            continue
        h = max(hs, key=lambda h: np.ptp(h[:, 0]) * np.ptp(h[:, 1]))
        for kd, a in hand_anchors(h).items():
            if kd == "ring" and not straight(h):
                pool.skip("openimages", "ring finger bent")
                continue
            pool.add(im, kd, "test_unseen", "openimages", p.stem, p.stem, a)


def from_openimages_ears(pool: Pool, src: Path) -> None:
    hands = {p.stem for d in ("oi", "oi2") for p in (src / d).glob("*.jpg")}
    train = json.loads((src / "oi_ears_train.json").read_text())  # Open Images' own train split; its val / test are our test
    for f, (x0, x1, y0, y1) in json.loads((src / "oi_ears.json").read_text()).items():
        p = src / f"oi_ears/{f}.jpg"
        if not p.exists() or f in hands:
            continue
        im = Image.open(p).convert("RGB")
        W, H = im.size
        h = (y1 - y0) * H
        if (x1 - x0) * W < 0.42 * h:
            pool.skip("openimages", "ear seen from the front")
            continue
        sp = "test_seen" if f not in train else "val" if frac("split:oi:" + f) < 0.12 else "train"
        pool.add(im, "earring", sp, "openimages", f, "ear_" + f,
                 {"anchor": [(x0 + x1) / 2 * W, y1 * H - 0.11 * h], "axis": [0, 1], "width": 0.28 * h})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", required=True, choices=["11k", "hagrid", "openimages", "ears"])
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1), help="HaGRID only: this part, of how many")
    a = ap.parse_args(argv)
    pool = Pool(a.out)
    {"11k": lambda: from_11k(pool, a.src, 10), "hagrid": lambda: from_hagrid(pool, a.src, a.src / "mp", *a.part),
     "openimages": lambda: from_openimages(pool, a.src, a.src / "mp"), "ears": lambda: from_openimages_ears(pool, a.src)}[a.only]()
    (a.out / f"pool_{a.only}{a.part[0]}.json").write_text(json.dumps(pool.rows))
    c: dict = {}
    for r in pool.rows:
        c[f"{r['kind']}/{r['split']}"] = c.get(f"{r['kind']}/{r['split']}", 0) + 1
    print(a.only, c, "| skipped", pool.skipped)


if __name__ == "__main__":
    main()
