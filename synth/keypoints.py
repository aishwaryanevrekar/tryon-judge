"""Anchor keypoints for *real* hand / ear photos.

Priority: a sidecar ``keypoints.json`` in the photo folder, then MediaPipe (if installed),
otherwise the photo is skipped. Sidecar format (pixel coordinates of the original photo):

    {
      "hand_01.jpg": {"kind": "ring", "anchor": [412, 300], "tip": [430, 180], "width": 70},
      "ear_07.jpg":  {"kind": "earring", "anchor": [220, 510], "width": 45}
    }

``anchor`` is the ring seat (between the ring-finger MCP and PIP joints) or the lobe piercing;
``tip`` is any point further along the ring finger (gives the finger axis); ``width`` is finger /
lobe width in px. A tiny labelling helper is: open the photo in any viewer, read the pixel coords.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def load_sidecar(folder: Path) -> dict:
    p = Path(folder) / "keypoints.json"
    if p.exists():
        return json.loads(p.read_text())
    return {}


def mediapipe_available() -> bool:
    try:
        import mediapipe  # noqa: F401
        return hasattr(mediapipe, "solutions")
    except Exception:  # noqa: BLE001
        return False


def mediapipe_keypoints(img: Image.Image, kind: str) -> dict | None:
    """Best-effort anchors from MediaPipe's legacy ``solutions`` API (hands / face mesh).

    Ring: anchor = 45% of the way from ring-finger MCP (13) to PIP (14); width ~ 0.85 x |MCP9 - MCP13|.
    Earring: Face Mesh has no true ear-lobe landmark; landmarks 177 / 401 (jaw, just below the ear)
    are used as an approximation. Prefer the sidecar for earrings.
    """
    if not mediapipe_available():
        return None
    import mediapipe as mp

    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    if kind == "ring":
        with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1) as hands:
            res = hands.process(arr)
        if not res.multi_hand_landmarks:
            return None
        lm = res.multi_hand_landmarks[0].landmark
        P = lambda i: np.array([lm[i].x * w, lm[i].y * h])  # noqa: E731
        mcp, pip = P(13), P(14)
        anchor = mcp + 0.45 * (pip - mcp)
        width = 0.85 * float(np.linalg.norm(P(9) - P(13)))
        return {"kind": "ring", "anchor": anchor.tolist(), "tip": pip.tolist(), "width": width}
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1) as fm:
        res = fm.process(arr)
    if not res.multi_face_landmarks:
        return None
    lm = res.multi_face_landmarks[0].landmark
    pts = {i: np.array([lm[i].x * w, lm[i].y * h]) for i in (177, 401, 234, 454)}
    face_w = float(np.linalg.norm(pts[234] - pts[454]))
    idx = 177 if lm[177].z < lm[401].z else 401  # the side facing the camera
    return {"kind": "earring", "anchor": pts[idx].tolist(), "width": 0.09 * face_w, "approximate": True}


def crop_around(img: Image.Image, kp: dict, out_px: int, rng) -> tuple[Image.Image, dict]:
    """Square crop centred (with jitter) on the anchor, resized to out_px. Returns new keypoints."""
    w, h = img.size
    ref = float(kp["width"])
    side = min(w, h, max(ref * rng.uniform(6, 9), 64))
    ax, ay = kp["anchor"]
    cx = ax + rng.uniform(-0.15, 0.15) * side
    cy = ay + rng.uniform(-0.15, 0.15) * side
    x0 = int(np.clip(cx - side / 2, 0, w - side))
    y0 = int(np.clip(cy - side / 2, 0, h - side))
    crop = img.convert("RGB").crop((x0, y0, x0 + int(side), y0 + int(side))).resize((out_px, out_px), Image.LANCZOS)
    s = out_px / side
    new = {"kind": kp["kind"], "anchor": [(ax - x0) * s, (ay - y0) * s], "width": ref * s}
    if "tip" in kp:
        new["tip"] = [(kp["tip"][0] - x0) * s, (kp["tip"][1] - y0) * s]
    return crop, new


def finger_axis(kp: dict) -> np.ndarray:
    if "tip" not in kp:
        return np.array([0.0, -1.0])
    d = np.asarray(kp["tip"], float) - np.asarray(kp["anchor"], float)
    n = float(np.linalg.norm(d))
    return d / n if n > 1e-6 else np.array([0.0, -1.0])


def axis_angle_deg(v) -> float:
    return math.degrees(math.atan2(v[1], v[0]))
