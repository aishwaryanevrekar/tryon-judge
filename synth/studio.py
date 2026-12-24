"""Draw jewellery on one photo with chosen settings, for the local demo. Same drawing code and labels as the training frames (synth.real)."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from core.schema import normalise_bbox
from synth import render
from synth.generate import Thresholds, derive_labels
from synth.pools import MIN_WIDTH, Segmenter
from synth.real import LOOPS, composite, crop, earring_layer, face_layer, loop_layers, style_of

MODELS = Path(__file__).resolve().parents[1] / "model" / "mediapipe"
SEE = {"ring": "one open hand with the ring finger stretched out", "bracelet": "one open hand with the bare wrist in view",
       "necklace": "one face from the front with a bare neck and hair off the neck", "nose_pin": "one face from the front",
       "bindi": "one face from the front with a clear forehead", "maang_tikka": "one face from the front with the hairline in view",
       "earring": "an ear: click the top of the ear, then the bottom of the lobe"}


@lru_cache(1)
def finder() -> Segmenter:
    return Segmenter(MODELS)


def tidy(im: Image.Image, side: int = 2400) -> Image.Image:
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((side, side), Image.LANCZOS)
    return im


def locate(im: Image.Image, kind: str, clicks: list | None = None) -> dict:
    """Where the product belongs: {anchor, axis, width}. Raises ValueError with a message the user can act on."""
    a = None
    if kind == "earring":
        if clicks and len(clicks) >= 2:
            (x0, y0), (x1, y1) = sorted(clicks[-2:], key=lambda p: p[1])
            h = math.hypot(x1 - x0, y1 - y0)
            a = {"anchor": [x1, y1 - 0.11 * h], "axis": [0, 1], "width": 0.28 * h}  # as for the training ears
    elif kind in ("ring", "bracelet"):
        from synth.pools import hand_anchors

        hs = finder().hand(im)
        if hs:
            a = hand_anchors(max(hs, key=lambda h: np.ptp(h[:, 0]) * np.ptp(h[:, 1]))).get(kind)
    elif kind == "necklace":
        a = finder().neck(im, finder().hand(im))
    else:
        a = finder().face_items(im, finder().hand(im)).get(kind)
    if a is None:
        raise ValueError(f"I could not find the right spot. The photo needs {SEE[kind]}.")
    x, y = a["anchor"]
    if not (0 < x < im.width and 0 < y < im.height):
        raise ValueError(f"The right spot is outside the photo. The photo needs {SEE[kind]}.")
    if a["width"] < 0.6 * MIN_WIDTH[kind]:
        raise ValueError("That part is too small in the photo. Move closer or use a sharper photo.")
    return {"kind": kind, "anchor": [float(x), float(y)], "axis": [float(v) for v in a["axis"]], "width": float(a["width"])}


def draw(im: Image.Image, a: dict, move: float = 0.0, scale: float = 1.0, tilt: float = 0.0, hide_back: bool = True,
         seed: int = 0, size: int = 640) -> tuple[Image.Image, dict]:
    """The photo cropped around the jewellery, and the settings with the faults they amount to."""
    kind, W = a["kind"], 2 * size
    rng = np.random.default_rng(seed)
    st = style_of(rng, kind, True)
    photo, anchor, axis, ref = crop(rng, im, a, W, False)
    side = np.array([-axis[1], axis[0]]) if kind in LOOPS or kind == "maang_tikka" else np.array([1.0, 0.0])
    if side[0] < 0:
        side = -side
    c = anchor + side * move * ref
    turns = st.get("earring") != "stud" and st.get("build") not in ("stud", "round")
    rot = tilt if turns else 0.0
    if kind in LOOPS:
        back, front = loop_layers(W, c, axis, ref, scale, rot, st)
        layers = [front] if hide_back else [back, front]
    elif kind == "earring":
        sc = render.Scene(Image.new("RGB", (W, W)), "earring", anchor, np.array([0.0, 1.0]), ref, None, None)
        layers = [earring_layer(rng, sc, c - anchor, scale, rot, st)]
    else:
        layers = [face_layer(W, kind, c, axis, ref, scale, rot, st)]
    seen = np.any([np.asarray(la)[..., 3] > 0 for la in layers], 0)
    p = {"kind": kind, "offset_norm": abs(move), "scale": scale, "rotation_deg": rot, "rotation_applicable": turns,
         "occlusion_applicable": kind in LOOPS, "occlusion_on": hide_back or kind not in LOOPS,
         "accessory_bbox": normalise_bbox(render.mask_bbox(seen), W, W) if seen.any() else None,
         "style": {k: list(v) if isinstance(v, tuple) else v for k, v in st.items()}}
    p["defects"] = derive_labels(p, Thresholds())
    return composite(photo, layers, ref).convert("RGB").resize((size, size), Image.LANCZOS), p
