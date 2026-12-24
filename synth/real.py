"""Try-on frames on real photos: rings, earrings, necklaces, bracelets, nose pins, bindis and maang tikkas with controlled, labelled defects.

    python -m synth.real --pool data/pool --out data/real --train 17500 --val 1050 --test-seen 1750 --test-unseen 600

Ring and bracelet photos of train and val are turned by a random angle before the jewellery is drawn.
Every split draws only from its own photos (see ``synth.pools``), so no person or photo is shared between splits, and
``test_unseen`` uses photo sources that training never sees for that product (rings and bracelets only). Products are balanced within a split.
Rose gold and purple stones appear only in the test sets, as unseen designs. Labels follow the same rule as ``synth.generate`` (thresholds on the known perturbation, with a gap between the clean
and the defect range). Three differences, both to keep labels defensible on a photo:

  * a ring, bracelet or necklace is displaced across the finger / wrist / neck (within 50 degrees), because sliding along
    the limb is still a natural way to wear it;
  * a maang tikka is displaced sideways for the same reason (up and down the parting is natural);
  * displacement of the large products stays below one neck or wrist width, so they remain in the frame.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from core.schema import DEFECTS, normalise_bbox
from synth import render
from synth.generate import GenConfig, _pick, make_record

KINDS = ("ring", "earring", "necklace", "bracelet", "nose_pin", "bindi", "maang_tikka")
LOOPS = ("ring", "bracelet", "necklace")
SPLITS = ("train", "val", "test_seen", "test_unseen")
TURN_KINDS = ("ring", "bracelet")  # earrings, necklaces and face products stay upright, because gravity matters there
TURN_SPLITS = ("train", "val")
SEEDS = {"train": 101, "val": 102, "test_seen": 103, "test_unseen": 104}
VIEW = {"ring": (6, 9), "earring": (4.6, 6.6), "necklace": (2.5, 3.2), "bracelet": (3.1, 4.0),
        "nose_pin": (4.2, 5.6), "bindi": (4.0, 5.5), "maang_tikka": (4.2, 5.6)}  # crop side, anchor widths
OFFSET_DEF = {"ring": (0.45, 1.6), "earring": (0.45, 1.6), "necklace": (0.4, 0.85), "bracelet": (0.45, 0.95),
              "nose_pin": (0.45, 1.6), "bindi": (0.45, 1.4), "maang_tikka": (0.45, 1.4)}


def crop(rng, im: Image.Image, r: dict, out: int, flip: bool, turn: float = 0.0):
    """Square crop around the anchor, ``out`` pixels wide. ``turn`` turns the photo (degrees, anticlockwise on screen), with
    the anchor and axis. A turned crop is taken from inside the photo, so it may be tighter; if it would have to be much
    tighter the photo stays upright. Returns image, anchor, axis, anchor width and the turn used."""
    ref, (ax, ay), axis = r["width"], r["anchor"], np.array(r["axis"], float)
    w, h = im.size
    if flip:
        im, ax, axis = im.transpose(Image.FLIP_LEFT_RIGHT), w - ax, axis * [-1, 1]
    side = min(w, h, ref * rng.uniform(*VIEW[r["kind"]]))
    jx, jy = rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12)
    if turn:
        turned = _turned(im, (ax, ay), axis, ref, side, (jx, jy), out, turn)
        if turned:
            return (*turned, turn)
    x0 = float(np.clip(ax - side / 2 + jx * side, 0, w - side))
    y0 = float(np.clip(ay - side / 2 + jy * side, 0, h - side))
    s = out / side
    im = im.convert("RGB").resize((out, out), Image.BICUBIC, box=(x0, y0, x0 + side, y0 + side))
    return im, np.array([(ax - x0) * s, (ay - y0) * s]), axis / np.linalg.norm(axis), ref * s, 0.0


def _turned(im: Image.Image, anchor, axis, ref: float, side: float, jitter, out: int, turn: float):
    """Cut the square that covers the turned crop, resize it (anti-aliased), turn it, and keep the middle."""
    w, h = im.size
    t = math.radians(turn)
    R = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])  # on screen, where y points down
    k = abs(math.cos(t)) + abs(math.sin(t)) + 3 / out  # side of the covering square, in crop sides
    a = np.array(anchor, float)
    edge = min(a[0], w - a[0], a[1], h - a[1])
    small = min(side, w / k, h / k, edge / (k / 2 - 0.12))  # keeps the anchor near the middle
    if small < 0.65 * side:
        return None
    s = out / small
    big = math.ceil(small * k * s)
    big += (big - out) % 2
    half = big / s / 2
    c = np.clip(a + R.T @ np.array(jitter) * small, half, [w - half, h - half])
    im = im.convert("RGB").resize((big, big), Image.BICUBIC, box=(max(0.0, c[0] - half), max(0.0, c[1] - half), min(w, c[0] + half), min(h, c[1] + half)))
    m = (big - out) // 2
    im = im.rotate(turn, Image.BICUBIC).crop((m, m, m + out, m + out))
    axis = R @ axis
    return im, out / 2 + R @ (a - c) * s, axis / np.linalg.norm(axis), float(ref * s)  # Pillow filters reject numpy numbers


NEW_METAL, NEW_GEM = "rose_gold", (160, 60, 200)  # designs kept for the test sets


def style_of(rng, kind: str, test: bool) -> dict:
    metals = [m for m in render.METALS if test or m != NEW_METAL]
    gems = [g for g in render.GEMS if test or g != NEW_GEM]
    st = {"metal": str(rng.choice(metals)), "gem": gems[int(rng.integers(len(gems)))] if rng.random() < 0.5 else None}
    if kind == "ring":
        st.update(band=float(rng.uniform(0.1, 0.2)), tilt_ratio=float(rng.uniform(0.25, 0.42)), reach=0.56, build="band")
    elif kind == "bracelet":
        st.update(band=float(rng.uniform(0.05, 0.14)), tilt_ratio=float(rng.uniform(0.2, 0.36)), reach=0.56,
                  build=str(rng.choice(["band", "beads"])))
    elif kind == "necklace":
        st.update(band=float(rng.uniform(0.022, 0.05)), tilt_ratio=float(rng.uniform(0.55, 1.05)), reach=0.56,
                  build=str(rng.choice(["band", "beads", "mangalsutra"])))
    elif kind == "nose_pin":
        st.update(build=str(rng.choice(["stud", "nath"])))
    elif kind == "bindi":
        st.update(build=str(rng.choice(["round", "drop"])), color=[(176, 16, 38), (120, 8, 30), (30, 18, 20), (200, 40, 90)][int(rng.integers(4))])
    elif kind == "maang_tikka":
        st.update(build=str(rng.choice(["disc", "drop"])))
    else:
        st.update(earring=str(rng.choice(["stud", "drop", "hoop"], p=[0.25, 0.45, 0.3])))
    return st


def loop_layers(W: int, c, axis, ref: float, scale: float, rot: float, st: dict):
    """Back and front half of a loop around a limb. ``axis`` is the side the front half bulges to."""
    vmaj, vmin = render.rot2(np.array([-axis[1], axis[0]]), rot), render.rot2(axis, rot)
    a = st["reach"] * ref * scale
    b = a * st["tilt_ratio"]
    back_b = min(b, 0.38 * a)
    band = max(2.0, st["band"] * ref * scale)
    base, hi, lo = render.METALS["black" if st["build"] == "mangalsutra" else st["metal"]]
    out = []
    for t0, t1, bb, dim in ((math.pi, 2 * math.pi, back_b, 0.72), (0, math.pi, b, 1.0)):
        im = Image.new("RGBA", (W, W), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        t = np.linspace(t0, t1, 160)
        P = c + a * np.cos(t)[:, None] * vmaj + bb * np.sin(t)[:, None] * vmin
        col = lambda x: tuple(int(v * dim) for v in x) + (255,)  # noqa: E731
        if st["build"] != "band":
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            n = max(6, int(L[-1] / (band * 1.05)))
            for q in np.linspace(0, L[-1], n):
                x, y = np.interp(q, L, P[:, 0]), np.interp(q, L, P[:, 1])
                r = band / 2
                d.ellipse([x - r, y - r, x + r, y + r], fill=col(lo))
                d.ellipse([x - r * .82, y - r * .82, x + r * .82, y + r * .82], fill=col(base))
                d.ellipse([x - r * .5, y - r * .6, x, y - r * .1], fill=col(hi))
        else:
            pts = [tuple(p) for p in P]
            d.line(pts, fill=col(lo), width=int(round(band)) + 2, joint="curve")
            d.line(pts, fill=col(base), width=int(round(band)), joint="curve")
            for u0, u1 in ((.12, .4), (.62, .74)):  # two highlights
                d.line(pts[int(u0 * 160):int(u1 * 160)], fill=col(hi), width=max(1, int(band / 3)), joint="curve")
        if t0 == 0 and st["gem"] is not None and st["build"] == "band":
            r = band * (1.15 if st["tilt_ratio"] < 0.5 else 1.6)
            g = c + (b + (0 if st["tilt_ratio"] < 0.5 else r)) * vmin
            d.ellipse([g[0] - r, g[1] - r, g[0] + r, g[1] + r], fill=lo + (255,))
            d.ellipse([g[0] - r * .8, g[1] - r * .8, g[0] + r * .8, g[1] + r * .8], fill=tuple(st["gem"]) + (255,))
            d.ellipse([g[0] - r * .35, g[1] - r * .5, g[0], g[1] - r * .15], fill=(255, 255, 255, 220))
        if t0 == 0 and st["build"] == "mangalsutra":  # two gold cups at the front of a black-bead chain
            gb, gh, gl = render.METALS["gold"]
            r = 1.5 * band
            for q in (-1, 1):
                g = c + (b + r) * vmin + q * 1.05 * r * vmaj
                d.ellipse([g[0] - r, g[1] - r, g[0] + r, g[1] + r], fill=gl + (255,))
                d.ellipse([g[0] - r * .85, g[1] - r * .85, g[0] + r * .85, g[1] + r * .85], fill=gb + (255,))
                d.ellipse([g[0] - r * .4, g[1] - r * .5, g[0] + r * .1, g[1]], fill=gh + (255,))
        out.append(im)
    return out


def face_layer(W: int, kind: str, c, axis, ref: float, scale: float, rot: float, st: dict) -> Image.Image:
    """Nose pin (stud or nath hoop), bindi, or maang tikka. ``axis`` points down the face."""
    im = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    dn = render.rot2(axis, rot)
    base, hi, lo = render.METALS[st["metal"]]
    gem = tuple(st["gem"]) if st["gem"] else base
    s = ref * scale

    def ball(p, r, outer, inner):
        d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=outer + (255,))
        d.ellipse([p[0] - r * .78, p[1] - r * .78, p[0] + r * .78, p[1] + r * .78], fill=inner + (255,))
        d.ellipse([p[0] - r * .45, p[1] - r * .5, p[0], p[1] - r * .1], fill=(255, 255, 255, 210))

    if kind == "nose_pin" and st["build"] == "stud":
        ball(c, 0.17 * s, lo, gem)
    elif kind == "nose_pin":
        R = 0.42 * s
        pts = render.ellipse_polygon(c + dn * R, R, R * 0.8, dn, n=80)
        w = max(2, int(0.075 * s))
        d.line(pts + pts[:2], fill=lo + (255,), width=w + 2, joint="curve")
        d.line(pts + pts[:2], fill=base + (255,), width=w, joint="curve")
        ball(c + dn * 2 * R, 0.1 * s, lo, gem)
    elif kind == "bindi":
        col = tuple(st["color"])
        r = 0.14 * s
        if st["build"] == "drop":
            tip = c - dn * 3.0 * r
            v = np.array([-dn[1], dn[0]])
            d.polygon([tuple(tip), tuple(c + v * r * .95), tuple(c + dn * r * .3), tuple(c - v * r * .95)], fill=col + (255,))
        d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=col + (255,))
        if st["gem"]:
            ball(c, 0.4 * r, base, hi)
    else:
        w = max(2, int(0.05 * s))
        top = c - dn * 1.5 * s
        d.line([tuple(top), tuple(c)], fill=lo + (255,), width=w + 2)
        d.line([tuple(top), tuple(c)], fill=base + (255,), width=w)
        r = 0.27 * s
        p = c + dn * r
        if st["build"] == "disc":
            ball(p, r, lo, base)
            ball(p, 0.5 * r, hi, gem)
            ball(p + dn * 1.35 * r, 0.3 * r, lo, hi)
        else:
            for q, col in ((1.0, lo), (0.86, base), (0.5, gem)):
                d.polygon(render.ellipse_polygon(p + dn * 0.25 * r, 1.3 * r * q, 0.85 * r * q, dn), fill=col + (255,))
    return im


def lit(layer: Image.Image, gain: float) -> Image.Image:
    a = np.asarray(layer).astype(np.float32)
    a[..., :3] = np.clip(a[..., :3] * gain, 0, 255)
    return Image.fromarray(a.astype(np.uint8))


def composite(photo: Image.Image, layers: list[Image.Image], ref: float) -> Image.Image:
    """Layers over the photo with a soft contact shadow, lit to the photo's own brightness."""
    lum = float(np.asarray(photo.convert("L")).mean())
    out = photo.convert("RGBA")
    for la in layers:
        sh = Image.new("RGBA", la.size, (0, 0, 0, 0))
        k = max(1, int(0.035 * ref))
        sh.paste((20, 10, 5, 110), (0, k), la.getchannel("A"))
        out = Image.alpha_composite(out, sh.filter(ImageFilter.GaussianBlur(max(1.0, 0.03 * ref))))
        out = Image.alpha_composite(out, lit(la, float(np.clip(0.62 + 0.38 * lum / 125, 0.7, 1.15))))
    return out


def frame(split: str, i: int, photos: list[dict], root: Path, cfg: GenConfig, clean: bool = False):
    kinds = [k for k in KINDS if any(r["kind"] == k for r in photos)]
    kind = kinds[i % len(kinds)]
    rng = np.random.default_rng([SEEDS[split], i])
    pool = [r for r in photos if r["kind"] == kind]
    n = i // len(kinds)  # walk through a shuffled list, so every photo is used before any repeats
    r = pool[int(np.random.default_rng([SEEDS[split], n // len(pool), len(pool)]).permutation(len(pool))[n % len(pool)])]
    W = cfg.size * cfg.supersample
    # training hands are nearly all upright; its own random stream, so that no other choice (or test frame) changes
    turn = float(np.random.default_rng([SEEDS[split], i, 1]).uniform(-180, 180)) if split in TURN_SPLITS and kind in TURN_KINDS else 0.0
    with Image.open(root / "img" / r["file"]) as im:
        photo, anchor, axis, ref, turn = crop(rng, im, r, W, split == "train" and rng.random() < 0.5, turn)
    st = style_of(rng, kind, split.startswith("test"))
    # a quarter of the training frames sit close to the pass / fail line; validation and test keep one fixed difficulty
    near = split == "train" and rng.random() < 0.25
    R = GenConfig(difficulty="hard").ranges() if near else cfg.ranges()
    wide = (0.33, 0.6) if near else OFFSET_DEF[kind]
    off, _ = _pick(rng, cfg.p_offset, R["offset_clean"], [wide])
    scale, _ = _pick(rng, cfg.p_scale, R["scale_clean"], [R["scale_small"], (1.35, 1.6) if kind == "necklace" and not near else R["scale_big"]])
    turns = st.get("earring") != "stud" and st.get("build") not in ("stud", "round")
    rot, _ = _pick(rng, cfg.p_rotation if turns else 0.0, R["rot_clean"], [R["rot_def"]])
    rot *= rng.choice([-1, 1])
    occ = kind in LOOPS
    occ_on = not (occ and rng.random() < cfg.p_occlusion)
    if clean:
        off, scale, rot, occ_on = 0.0, 1.0, 0.0, True
    ang = float(rng.uniform(0, 2 * math.pi)) if kind in ("earring", "nose_pin", "bindi") else (
        math.atan2(axis[0], -axis[1]) + math.pi * int(rng.integers(2)) + math.radians(float(rng.uniform(-50, 50))))
    c = anchor + render.unit(ang) * off * ref
    if kind in ("nose_pin", "bindi", "maang_tikka"):
        layer = face_layer(W, kind, c, axis, ref, scale, rot, st)
        extent, layers = np.asarray(layer)[..., 3] > 0, [layer]
    elif kind == "earring":
        sc = render.Scene(Image.new("RGB", (W, W)), "earring", anchor, np.array([0.0, 1.0]), ref, None, None)
        layer = earring_layer(rng, sc, c - anchor, scale, rot, st)
        extent, layers = np.asarray(layer)[..., 3] > 0, [layer]
    else:
        back, front = loop_layers(W, c, axis, ref, scale, rot, st)
        extent = (np.asarray(back)[..., 3] > 0) | (np.asarray(front)[..., 3] > 0)
        # the limb hides the back half; an earlier version hid only the part over the limb and left stubs beside it
        layers = [front] if occ_on else [back, front]
        if occ_on:
            extent = np.asarray(front)[..., 3] > 0
    img, ph = render.finish(rng, composite(photo, layers, ref).convert("RGB"), cfg.size)
    k = cfg.supersample
    params = {"kind": kind, "offset_norm": round(off, 4), "offset_angle_rad": round(ang, 4), "scale": round(scale, 4),
              "rotation_deg": round(float(rot), 3), "rotation_applicable": turns, "occlusion_applicable": occ, "occlusion_on": occ_on,
              "ref_px": round(ref / k, 2), "offset_px": round(off * ref / k, 2),
              "style": {a: (list(b) if isinstance(b, tuple) else b) for a, b in st.items()},
              "new_design": st["metal"] == NEW_METAL or st["gem"] == NEW_GEM, "scene": {"photo": r["file"], "source": r["source"], "person": r["person"]}, "photometric": ph,
              "jpeg_quality": int(rng.integers(cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1)),
              "accessory_bbox": normalise_bbox(render.mask_bbox(extent), W, W)}
    if turn:
        params["turn_deg"] = round(turn, 2)
    return img, params


def earring_layer(rng, scene, offset, scale, rot, st):
    """The project's own earring drawing on a transparent layer: drawn twice, on black and on white, to recover alpha."""
    W = scene.image.size[0]
    a = []
    for v in (0, 255):
        scene.image = Image.new("RGB", (W, W), (v,) * 3)
        a.append(np.asarray(render.render_earring(rng, scene, offset, scale, rot, True, st)).astype(np.float32))
    alpha = np.clip(255 - (a[1] - a[0]).mean(-1), 0, 255)
    rgb = np.clip(a[0] * 255 / np.maximum(alpha, 1)[..., None], 0, 255)
    return Image.fromarray(np.dstack([rgb, alpha]).astype(np.uint8))


def load_pool(root: Path) -> list[dict]:
    rows = [r for f in sorted(root.glob("pool*.json")) for r in json.loads(f.read_text())]
    bad = {ln.strip() for ln in open(root / "exclude.txt")} if (root / "exclude.txt").exists() else set()
    good = {ln.strip() for ln in open(root / "keep.txt")} if (root / "keep.txt").exists() else None
    return [r for r in rows if r["file"] not in bad and (r["source"] != "openimages" or good is None or r["file"] in good)]


def _job(a):
    split, i, photos, root, cfg, out = a
    img, params = frame(split, i, photos, root, cfg)
    rel = f"images/{split}_{i:06d}.jpg"
    img.save(out / rel, quality=params["jpeg_quality"])
    rec = make_record(i, rel, params, cfg, split)
    rec["id"] = f"real-{split}-{i:06d}"
    rec["source"] = params["scene"]["source"]
    return rec


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    for s, n in zip(SPLITS, (17500, 1050, 1750, 600)):
        ap.add_argument("--" + s.replace("_", "-"), type=int, default=n)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size", type=int, default=640)
    a = ap.parse_args(argv)
    rows = load_pool(a.pool)
    by = {s: [r for r in rows if r["split"] == s] for s in SPLITS}
    who = {s: {r["person"] for r in by[s]} for s in SPLITS}
    for k, s in enumerate(SPLITS):
        for t in SPLITS[k + 1:]:
            assert not who[s] & who[t], f"people shared between {s} and {t}"
    for kd in KINDS:
        assert not ({r["source"] for r in by["train"] if r["kind"] == kd} & {r["source"] for r in by["test_unseen"] if r["kind"] == kd}), kd
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    cfg = GenConfig(size=a.size, difficulty="normal")
    meta = {"config": asdict(cfg), "defects": list(DEFECTS), "photos": {s: {k: sum(r["kind"] == k for r in by[s]) for k in KINDS} for s in SPLITS}}
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for s in SPLITS:
            n = getattr(a, s)
            recs = pool.map(_job, ((s, i, by[s], a.pool, cfg, a.out) for i in range(n)), chunksize=16) if n else []
            (a.out / f"{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
            meta[s] = {"n": n, "pass": sum(r["verdict"] == "pass" for r in recs)}
            print(s, meta[s], file=sys.stderr, flush=True)
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta["photos"]))


if __name__ == "__main__":
    main()
