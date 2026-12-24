"""Synthetic try-on defect dataset generator (CPU only, deterministic).

    python -m synth.generate --out data/synth --n 2000 --seed 0
    python -m synth.generate --out data/real_comp --n 500 --photos my_hand_photos/   # real backgrounds
    python -m synth.generate --out data/synth_shoes --n 2000 --shoe-fraction 0.25    # add side-view shoes

Each frame composites a procedurally drawn ring, earring or shoe onto a (synthetic or real) hand / ear / foot,
with controlled perturbations. Labels are *derived from the perturbation parameters* by
:func:`derive_labels`; there is a deliberate gap between the "clean jitter" range and the "defect"
range so labels are unambiguous (use ``--difficulty hard`` to shrink the gap).

Output layout::

    <out>/images/000123.jpg
    <out>/{train,val,test}.jsonl     # one record per image (HF datasets "json" loader compatible)
    <out>/meta.json                  # config + label statistics
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from core.schema import DEFECTS, JUDGE_PROMPT, JUDGE_PROMPT_CLS, build_target, normalise_bbox
from synth import render
from synth.keypoints import crop_around, finger_axis, load_sidecar, mediapipe_keypoints


@dataclass
class Thresholds:
    """Label boundaries applied to perturbation parameters (in units of finger / lobe width)."""
    offset: float = 0.30          # |offset| / ref_px
    scale_low: float = 0.85
    scale_high: float = 1.18
    rotation_deg: float = 15.0


@dataclass
class GenConfig:
    n: int = 2000
    seed: int = 0
    size: int = 384
    supersample: int = 2
    ring_fraction: float = 0.6        # remaining frames are earrings (and shoes, see shoe_fraction)
    shoe_fraction: float = 0.0        # side-view shoe frames (0 keeps the original ring/earring stream)
    localise: bool = True             # chat target includes the defect bbox (schema v2)
    p_offset: float = 0.25
    p_scale: float = 0.2
    p_rotation: float = 0.2
    p_occlusion: float = 0.2
    p_hair_lock: float = 0.5          # earrings: chance a hair lock exists (makes occlusion applicable)
    difficulty: str = "normal"        # normal | hard
    split: tuple = (0.8, 0.1, 0.1)
    jpeg_quality: tuple = (70, 95)
    thresholds: Thresholds = field(default_factory=Thresholds)

    def ranges(self) -> dict:
        if self.difficulty == "hard":
            return {"offset_clean": (0.0, 0.15), "offset_def": (0.33, 0.7),
                    "scale_clean": (0.93, 1.07), "scale_small": (0.72, 0.83), "scale_big": (1.2, 1.4),
                    "rot_clean": (0.0, 8.0), "rot_def": (17.0, 35.0)}
        return {"offset_clean": (0.0, 0.12), "offset_def": (0.45, 1.6),
                "scale_clean": (0.92, 1.08), "scale_small": (0.55, 0.75), "scale_big": (1.35, 1.9),
                "rot_clean": (0.0, 8.0), "rot_def": (25.0, 75.0)}


# ----------------------------------------------------------------------------- labels
def derive_labels(p: dict, th: Thresholds) -> list[str]:
    """Ground-truth defects as a pure function of the perturbation parameters."""
    out = []
    if p["offset_norm"] > th.offset:
        out.append("floating_offset")
    if p["scale"] < th.scale_low or p["scale"] > th.scale_high:
        out.append("wrong_scale")
    if p["rotation_applicable"] and abs(p["rotation_deg"]) > th.rotation_deg:
        out.append("wrong_rotation")
    if p["occlusion_applicable"] and not p["occlusion_on"]:
        out.append("missing_occlusion")
    return [d for d in DEFECTS if d in out]


def severity(p: dict, defects: list[str], th: Thresholds) -> float:
    """0 = clean, 1 = extreme. Max over per-defect normalised magnitudes."""
    s = [0.0]
    if "floating_offset" in defects:
        s.append(min(1.0, p["offset_norm"] / 1.6))
    if "wrong_scale" in defects:
        s.append(min(1.0, abs(math.log(p["scale"])) / math.log(1.9)))
    if "wrong_rotation" in defects:
        s.append(min(1.0, abs(p["rotation_deg"]) / 75.0))
    if "missing_occlusion" in defects:
        s.append(0.5)
    return round(max(s), 3)


def severity_bin(sev: float, defects: list[str]) -> str:
    if not defects:
        return "none"
    return "minor" if sev < 0.6 else "major"


def make_reason(p: dict, defects: list[str]) -> str:
    acc = p["kind"]
    anchor = {"ring": "finger", "earring": "ear lobe", "shoe": "foot", "necklace": "base of the neck", "bracelet": "wrist",
              "nose_pin": "nostril", "bindi": "point between the brows", "maang_tikka": "centre of the hairline"}[acc]
    unit_name = {"ring": "finger-widths", "earring": "lobe-widths", "shoe": "foot-heights", "necklace": "neck-widths", "bracelet": "wrist-widths",
                 "nose_pin": "half-nose-widths", "bindi": "eye-gaps", "maang_tikka": "eye-gaps"}[acc]
    if not defects:
        if acc == "ring":
            return "The ring sits on the finger at a plausible size and angle, and the finger hides the back of the band."
        if acc == "shoe":
            return "The shoe sits on the foot at a plausible size and angle, and the trouser hem covers the collar."
        if acc == "necklace":
            return "The necklace sits around the base of the neck at a plausible size and angle, and the neck hides its back part."
        if acc == "bracelet":
            return "The bracelet sits on the wrist at a plausible size and angle, and the wrist hides the back of the band."
        if acc in ("nose_pin", "bindi", "maang_tikka"):
            return f"The {acc.replace('_', ' ')} sits on the {anchor} at a plausible size and angle."
        return "The earring hangs from the ear lobe at a plausible size and angle."
    parts = []
    if "floating_offset" in defects:
        parts.append(f"the {acc.replace('_', ' ')} is {p['offset_norm']:.1f} {unit_name} away from the {anchor}"
                     + {"earring": " (not on the lobe)", "ring": " (floating)", "shoe": " (not on the foot)"}.get(acc, " (floating)"))
    if "wrong_scale" in defects:
        parts.append(f"it is {'too large' if p['scale'] > 1 else 'too small'} ({p['scale']:.2f}x)")
    if "wrong_rotation" in defects:
        parts.append(f"it is rotated {abs(p['rotation_deg']):.0f} degrees off"
                     + {"ring": " the finger's cross-axis", "earring": " vertical, not hanging with gravity",
                        "shoe": " the foot's axis, so the sole leaves the floor",
                        "necklace": " level, so it does not hang with gravity", "bracelet": " the wrist's cross-axis"}.get(acc, " the face's vertical line"))
    if "missing_occlusion" in defects:
        parts.append({"ring": "the back of the band is drawn over the finger",
                      "earring": "the earring is drawn over the hair that should cover it",
                      "shoe": "the shoe collar is drawn over the trouser hem that should cover it",
                      "necklace": "the back of the chain is drawn over the throat",
                      "bracelet": "the back of the band is drawn over the wrist"}[acc])
    s = "; ".join(parts)
    return s[0].upper() + s[1:] + "."


# ----------------------------------------------------------------------------- sampling
def _pick(rng, p_def: float, clean: tuple, defect_ranges: list[tuple]) -> tuple[float, bool]:
    if rng.random() < p_def:
        lo, hi = defect_ranges[int(rng.integers(len(defect_ranges)))]
        return float(rng.uniform(lo, hi)), True
    return float(rng.uniform(*clean)), False


def sample_perturbation(rng, cfg: GenConfig, kind: str, style: dict, hair_lock: bool) -> dict:
    R = cfg.ranges()
    off_mag, _ = _pick(rng, cfg.p_offset, R["offset_clean"], [R["offset_def"]])
    off_ang = float(rng.uniform(0, 2 * math.pi))
    scale, _ = _pick(rng, cfg.p_scale, R["scale_clean"], [R["scale_small"], R["scale_big"]])
    rot_applicable = kind in ("ring", "shoe") or style.get("earring") in ("drop", "hoop")
    rot, _ = _pick(rng, cfg.p_rotation if rot_applicable else 0.0, R["rot_clean"], [R["rot_def"]])
    rot *= 1 if rng.random() < 0.5 else -1
    occ_applicable = kind in ("ring", "shoe") or hair_lock
    occ_on = not (occ_applicable and rng.random() < cfg.p_occlusion)
    return {"offset_norm": round(off_mag, 4), "offset_angle_rad": round(off_ang, 4),
            "scale": round(scale, 4), "rotation_deg": round(rot, 3),
            "rotation_applicable": rot_applicable, "occlusion_applicable": occ_applicable,
            "occlusion_on": occ_on}


def sample_style(rng, kind: str) -> dict:
    st = {"metal": str(rng.choice(list(render.METALS))),
          "gem": tuple(int(x) for x in render.GEMS[int(rng.integers(len(render.GEMS)))]) if rng.random() < 0.5 else None}
    if kind == "ring":
        st.update(band=float(rng.uniform(0.1, 0.18)), tilt_ratio=float(rng.uniform(0.3, 0.42)))
    elif kind == "shoe":
        st.update(shoe_color=tuple(int(x) for x in render.SHOE_COLORS[int(rng.integers(len(render.SHOE_COLORS)))]),
                  sole_color=(245, 245, 240) if rng.random() < 0.6 else (35, 35, 35))
    else:
        st.update(earring=str(rng.choice(["stud", "drop", "hoop"], p=[0.25, 0.45, 0.3])))
    return st


# ----------------------------------------------------------------------------- real photos
@dataclass
class PhotoPool:
    items: list  # (path, keypoints dict)

    @classmethod
    def from_folder(cls, folder: str | Path) -> "PhotoPool":
        folder = Path(folder)
        side = load_sidecar(folder)
        items = []
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            kp = side.get(f.name)
            if kp is None:
                try:
                    with Image.open(f) as im:
                        kp = mediapipe_keypoints(im, "ring") or mediapipe_keypoints(im, "earring")
                except Exception as e:  # noqa: BLE001
                    print(f"[synth] skip {f.name}: {e}", file=sys.stderr)
            if kp is None:
                print(f"[synth] skip {f.name}: no keypoints (add keypoints.json or install mediapipe)", file=sys.stderr)
                continue
            items.append((f, kp))
        return cls(items)


def scene_from_photo(rng, path: Path, kp: dict, W: int) -> render.Scene:
    with Image.open(path) as im:
        img, kp2 = crop_around(im, kp, W, rng)
    anchor = np.asarray(kp2["anchor"], float)
    ref = float(kp2["width"])
    if kp2["kind"] == "ring":
        axis = finger_axis(kp2)
        # approximate finger segment around the ring seat as the occluder
        occ = render.poly_mask(img.size, [render.capsule_polygon(anchor - axis * 1.2 * ref,
                                                                 anchor + axis * 1.6 * ref, ref / 2)])
        return render.Scene(img, "ring", anchor, axis, ref, occ, meta={"photo": path.name})
    return render.Scene(img, "earring", anchor, np.array([0.0, 1.0]), ref, None, None,
                        meta={"photo": path.name, "approximate_anchor": bool(kp2.get("approximate", False))})


# ----------------------------------------------------------------------------- one frame
CLEAN_OVERRIDE = {"offset_norm": 0.0, "scale": 1.0, "rotation_deg": 0.0, "occlusion_on": True}


def generate_one(idx: int, cfg: GenConfig, photos: PhotoPool | None = None,
                 override: dict | None = None) -> tuple[Image.Image, dict]:
    """Render frame ``idx``. ``override`` replaces sampled perturbation values *after* sampling, so the
    random stream (scene, style, photometrics) is unchanged: ``override=CLEAN_OVERRIDE`` renders the exact
    clean counterfactual twin of a defective frame (same hand/ear/background, defect removed)."""
    rng = np.random.default_rng([cfg.seed, idx])
    W = cfg.size * cfg.supersample
    anchor_target = np.array([W / 2, W / 2]) + rng.uniform(-0.15, 0.15, 2) * W

    if photos is not None and photos.items:
        path, kp = photos.items[int(rng.integers(len(photos.items)))]
        scene = scene_from_photo(rng, path, kp, W)
        kind = scene.kind
        hair_lock = False
    else:
        u = rng.random()
        kind = ("ring" if u < cfg.ring_fraction
                else "shoe" if u < cfg.ring_fraction + cfg.shoe_fraction else "earring")
        hair_lock = kind == "earring" and rng.random() < cfg.p_hair_lock
        if kind == "ring":
            scene = render.draw_hand(rng, W, anchor_target)
        elif kind == "shoe":
            scene = render.draw_foot(rng, W, anchor_target)
        else:
            scene = render.draw_ear(rng, W, anchor_target, hair_lock)

    style = sample_style(rng, kind)
    p = sample_perturbation(rng, cfg, kind, style, hair_lock)
    if override:
        p.update({k: v for k, v in override.items() if k in p})
    offset_px = render.unit(p["offset_angle_rad"]) * p["offset_norm"] * scene.ref_px
    fn = {"ring": render.render_ring, "earring": render.render_earring, "shoe": render.render_shoe}[kind]
    img, extent = fn(rng, scene, offset_px, p["scale"], p["rotation_deg"], p["occlusion_on"], style,
                     return_mask=True)
    img, photo_params = render.finish(rng, img, cfg.size)
    box = render.mask_bbox(extent)

    params = {"kind": kind, **p, "ref_px": round(scene.ref_px / cfg.supersample, 2),
              "offset_px": round(p["offset_norm"] * scene.ref_px / cfg.supersample, 2),
              "style": {k: (list(v) if isinstance(v, tuple) else v) for k, v in style.items()},
              "scene": scene.meta, "photometric": photo_params,
              "jpeg_quality": int(rng.integers(cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1)),
              # accessory extent on the 0..1000 grid (where a localising judge should point); None if off-frame
              "accessory_bbox": normalise_bbox(box, W, W)}
    if override:
        params["override"] = dict(override)
    return img, params


def _split_of(idx: int, seed: int, split: tuple) -> str:
    h = int(hashlib.sha1(f"{seed}:{idx}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < split[0]:
        return "train"
    return "val" if h < split[0] + split[1] else "test"


def make_record(idx: int, rel_image: str, params: dict, cfg: GenConfig, split: str) -> dict:
    defects = derive_labels(params, cfg.thresholds)
    reason = make_reason(params, defects)
    sev = severity(params, defects, cfg.thresholds)
    bbox = params.get("accessory_bbox") if defects else None
    target = build_target(defects, reason, bbox) if cfg.localise else build_target(defects, reason)
    prompt = JUDGE_PROMPT if cfg.localise else JUDGE_PROMPT_CLS
    return {
        "id": f"{cfg.seed}-{idx:06d}",
        "image": rel_image,
        "split": split,
        "accessory": params["kind"],
        "verdict": "fail" if defects else "pass",
        "defects": defects,
        "labels": {d: int(d in defects) for d in DEFECTS},
        "severity": sev,
        "severity_bin": severity_bin(sev, defects),
        "bbox": bbox,                       # gold defect box (0..1000 grid), None for a pass
        "params": params,
        "prompt_version": "v2-bbox" if cfg.localise else "v1",
        "target": target,
        "messages": [
            {"role": "user", "content": [{"type": "image", "image": rel_image},
                                         {"type": "text", "text": prompt}]},
            {"role": "assistant", "content": [{"type": "text", "text": target}]},
        ],
    }


def _render_and_save(args):
    idx, cfg, photos, out = args
    img, params = generate_one(idx, cfg, photos)
    rel = f"images/{idx:06d}.jpg"
    img.save(Path(out) / rel, quality=params["jpeg_quality"])
    return idx, rel, params


def generate_dataset(out: str | Path, cfg: GenConfig, photos_dir: str | None = None, log_every: int = 200,
                     workers: int = 1) -> dict:
    """Render cfg.n frames. Output is byte-identical for any number of workers."""
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    photos = PhotoPool.from_folder(photos_dir) if photos_dir else None
    if photos is not None and not photos.items:
        raise SystemExit("No usable photos (need keypoints.json or mediapipe). Run without --photos for procedural scenes.")
    files = {s: open(out / f"{s}.jsonl", "w") for s in ("train", "val", "test")}
    stats = {"n": 0, "by_split": {}, "by_accessory": {}, "pass": 0, "defect_counts": {d: 0 for d in DEFECTS}}
    try:
        jobs = ((i, cfg, photos, str(out)) for i in range(cfg.n))
        if workers > 1:
            import multiprocessing as mp
            pool = mp.get_context("spawn").Pool(workers)
            results = pool.imap(_render_and_save, jobs, chunksize=16)  # ordered -> deterministic JSONL
        else:
            pool, results = None, map(_render_and_save, jobs)
        for idx, rel, params in results:
            split = _split_of(idx, cfg.seed, cfg.split)
            rec = make_record(idx, rel, params, cfg, split)
            files[split].write(json.dumps(rec) + "\n")
            stats["n"] += 1
            stats["by_split"][split] = stats["by_split"].get(split, 0) + 1
            stats["by_accessory"][rec["accessory"]] = stats["by_accessory"].get(rec["accessory"], 0) + 1
            stats["pass"] += rec["verdict"] == "pass"
            for d in rec["defects"]:
                stats["defect_counts"][d] += 1
            if log_every and (idx + 1) % log_every == 0:
                print(f"[synth] {idx + 1}/{cfg.n}", file=sys.stderr)
        if pool is not None:
            pool.close()
            pool.join()
    finally:
        for f in files.values():
            f.close()
    meta = {"config": asdict(cfg), "photos_dir": photos_dir, "stats": stats, "defects": list(DEFECTS)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--ring-fraction", type=float, default=0.6)
    ap.add_argument("--shoe-fraction", type=float, default=0.0,
                    help="share of side-view shoe frames (taken from the earring share)")
    ap.add_argument("--no-bbox", action="store_true", help="classification-only targets (schema v1, no bbox)")
    ap.add_argument("--difficulty", choices=["normal", "hard"], default="normal")
    ap.add_argument("--workers", type=int, default=1, help="parallel render processes (output is identical)")
    ap.add_argument("--photos", default=None, help="folder of real hand/ear photos (+ keypoints.json or mediapipe)")
    a = ap.parse_args(argv)
    if a.ring_fraction + a.shoe_fraction > 1:
        ap.error("--ring-fraction + --shoe-fraction must be <= 1")
    cfg = GenConfig(n=a.n, seed=a.seed, size=a.size, ring_fraction=a.ring_fraction, shoe_fraction=a.shoe_fraction,
                    difficulty=a.difficulty, localise=not a.no_bbox)
    meta = generate_dataset(a.out, cfg, a.photos, workers=a.workers)
    print(json.dumps(meta["stats"], indent=2))


if __name__ == "__main__":
    main()
