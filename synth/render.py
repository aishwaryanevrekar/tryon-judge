"""Procedural drawing: synthetic hands / ears, rings / earrings, and layer compositing.

All geometry is computed in pixel coordinates of a supersampled canvas (SS x final size)
and the final frame is downsampled with a Lanczos filter for anti-aliasing.
Everything is driven by a numpy Generator, so a (seed, index) pair fully determines a frame.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SKIN_TONES = [  # light -> deep, RGB
    (255, 224, 196), (241, 194, 160), (224, 172, 135), (198, 142, 103),
    (170, 115, 80), (141, 85, 54), (110, 66, 42), (84, 50, 33),
]
METALS = {
    "gold": ((212, 175, 55), (255, 236, 150), (140, 105, 20)),
    "silver": ((192, 192, 200), (250, 250, 255), (110, 110, 120)),
    "rose_gold": ((200, 130, 110), (250, 200, 185), (130, 75, 60)),
    "black": ((45, 45, 50), (130, 130, 140), (15, 15, 18)),
}
GEMS = [(220, 30, 60), (40, 90, 220), (30, 170, 90), (240, 240, 255), (160, 60, 200)]
HAIR = [(25, 18, 15), (60, 40, 25), (110, 75, 40), (170, 130, 80), (90, 30, 20)]


# ----------------------------------------------------------------------------- geometry
def unit(a: float) -> np.ndarray:
    """Unit vector for an image-space angle (radians, 0 = +x, y grows downward)."""
    return np.array([math.cos(a), math.sin(a)])


def rot2(v: np.ndarray, deg: float) -> np.ndarray:
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def capsule_polygon(p0, p1, r: float, n: int = 14) -> list[tuple[float, float]]:
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    ang = math.atan2(d[1], d[0])
    pts = []
    for k in range(n + 1):  # cap around p1
        t = ang - math.pi / 2 + math.pi * k / n
        pts.append(tuple(p1 + r * unit(t)))
    for k in range(n + 1):  # cap around p0
        t = ang + math.pi / 2 + math.pi * k / n
        pts.append(tuple(p0 + r * unit(t)))
    return pts


def ellipse_polygon(c, a: float, b: float, major_dir, n: int = 64) -> list[tuple[float, float]]:
    c = np.asarray(c, float)
    v = np.asarray(major_dir, float) / (np.linalg.norm(major_dir) + 1e-9)
    u = np.array([-v[1], v[0]])
    return [tuple(c + a * math.cos(t) * v + b * math.sin(t) * u)
            for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def poly_mask(size: tuple[int, int], polys) -> np.ndarray:
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    for p in polys:
        d.polygon(p, fill=255)
    return np.asarray(m) > 127


def jitter_color(rng, c, amt=12):
    return tuple(int(np.clip(x + rng.integers(-amt, amt + 1), 0, 255)) for x in c)


def shade(c, f):
    return tuple(int(np.clip(x * f, 0, 255)) for x in c)


# ----------------------------------------------------------------------------- backgrounds
def background(rng, W: int) -> Image.Image:
    c1 = rng.integers(20, 235, 3)
    c2 = rng.integers(20, 235, 3)
    ang = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:W, 0:W] / W
    t = (xx * math.cos(ang) + yy * math.sin(ang))
    t = (t - t.min()) / (t.max() - t.min() + 1e-9)
    img = (c1[None, None, :] * (1 - t[..., None]) + c2[None, None, :] * t[..., None])
    img += rng.normal(0, rng.uniform(2, 9), img.shape)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(int(rng.integers(0, 6))):  # clutter blobs / stripes
        col = tuple(int(x) for x in rng.integers(0, 255, 3))
        x0, y0 = rng.uniform(0, W, 2)
        s = rng.uniform(0.05, 0.3) * W
        if rng.random() < 0.5:
            d.ellipse([x0, y0, x0 + s, y0 + s * rng.uniform(0.3, 1.5)], fill=col)
        else:
            d.line([x0, y0, x0 + rng.uniform(-1, 1) * W, y0 + rng.uniform(-1, 1) * W],
                   fill=col, width=int(rng.uniform(0.01, 0.05) * W))
    return im.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 4) * W / 384))


# ----------------------------------------------------------------------------- scenes
@dataclass
class Scene:
    """A base image plus the anchor geometry an accessory must respect."""
    image: Image.Image             # RGB, supersampled size
    kind: str                      # "ring" | "earring" | "shoe"
    anchor: np.ndarray             # px
    axis: np.ndarray               # unit vector: ring -> towards finger tip; earring -> gravity (down)
    ref_px: float                  # finger width (ring) or lobe width (earring)
    occluder_mask: np.ndarray | None = None   # ring: finger pixels that hide the back of the band
    hair_layer: Image.Image | None = None     # RGBA layer that must cover the accessory (earring: hair lock;
                                              # shoe: trouser hem)
    meta: dict = field(default_factory=dict)


def draw_hand(rng, W: int, anchor_target: np.ndarray) -> Scene:
    img = background(rng, W)
    fw = rng.uniform(0.085, 0.115) * W
    skin = jitter_color(rng, SKIN_TONES[int(rng.integers(len(SKIN_TONES)))])
    edge = shade(skin, 0.78)
    mirror = -1.0 if rng.random() < 0.5 else 1.0
    theta = rng.uniform(0, 360)

    # canonical frame: knuckle line at y=0, fingers point to -y
    xs = np.array([-1.55, -0.52, 0.52, 1.52]) * fw * rng.uniform(1.0, 1.1)
    ys = np.array([0.25, 0.0, 0.1, 0.45]) * fw
    lengths = np.array([3.2, 3.6, 3.4, 2.6]) * fw * rng.uniform(0.9, 1.1, 4)
    splay = np.array([-9, -3, 3, 10]) + rng.uniform(-4, 4, 4)
    widths = np.array([0.98, 1.0, 0.95, 0.82]) * fw
    ring_frac = rng.uniform(0.24, 0.34)

    fingers = []
    for i in range(4):
        base = np.array([xs[i] * mirror, ys[i]])
        d = np.array([math.sin(math.radians(splay[i] * mirror)), -math.cos(math.radians(splay[i]))])
        fingers.append((base, base + d * lengths[i], widths[i], d))
    thumb_base = np.array([-2.0 * fw * mirror, 2.2 * fw])
    td = np.array([-0.75 * mirror, -0.66])
    td /= np.linalg.norm(td)
    thumb = (thumb_base, thumb_base + td * 2.6 * fw, 1.15 * fw, td)

    rb, rt, rw, rd = fingers[2]
    anchor_c = rb + rd * ring_frac * np.linalg.norm(rt - rb)

    def to_img(p):
        q = rot2(np.asarray(p, float) - anchor_c, theta)
        return q + anchor_target

    draw = ImageDraw.Draw(img)
    palm_c = to_img([0.0, 2.3 * fw])
    palm_dir = rot2(np.array([1.0, 0.0]), theta)
    draw.polygon(ellipse_polygon(palm_c, 2.45 * fw, 2.6 * fw, palm_dir), fill=edge)
    draw.polygon(ellipse_polygon(palm_c, 2.35 * fw, 2.5 * fw, palm_dir), fill=skin)
    draw.polygon(capsule_polygon(to_img([0, 4.0 * fw]), to_img([0, 7 * fw]), 1.7 * fw), fill=skin)  # wrist

    occluder = None
    for idx, (b, t, w, d) in enumerate([thumb] + fingers):
        b_i, t_i = to_img(b), to_img(t)
        draw.polygon(capsule_polygon(b_i, t_i, w / 2 + 0.04 * fw), fill=edge)
        poly = capsule_polygon(b_i, t_i, w / 2)
        draw.polygon(poly, fill=jitter_color(rng, skin, 4))
        L = np.linalg.norm(t_i - b_i)
        di = (t_i - b_i) / (L + 1e-9)
        perp = np.array([-di[1], di[0]])
        for f in (0.5, 0.75):  # knuckle creases
            c = b_i + di * L * f
            draw.line([tuple(c - perp * w * 0.3), tuple(c + perp * w * 0.3)], fill=shade(skin, 0.82),
                      width=max(1, int(0.03 * fw)))
        nail_c = t_i - di * w * 0.45
        draw.polygon(ellipse_polygon(nail_c, w * 0.32, w * 0.24, di), fill=jitter_color(rng, (250, 215, 210), 10))
        if idx == 3:  # ring finger (thumb is idx 0)
            occluder = poly_mask(img.size, [poly])

    axis = rot2(rd, theta)
    return Scene(img, "ring", anchor_target.copy(), axis / np.linalg.norm(axis), float(rw), occluder,
                 meta={"hand_rotation_deg": round(float(theta), 2), "mirrored": bool(mirror < 0)})


def draw_ear(rng, W: int, anchor_target: np.ndarray, hair_lock: bool) -> Scene:
    img = background(rng, W)
    skin = jitter_color(rng, SKIN_TONES[int(rng.integers(len(SKIN_TONES)))])
    edge = shade(skin, 0.75)
    hair_c = jitter_color(rng, HAIR[int(rng.integers(len(HAIR)))], 10)
    ew = rng.uniform(0.15, 0.2) * W
    eh = ew * rng.uniform(1.6, 1.85)
    tilt = rng.uniform(-15, 15)
    mirror = -1.0 if rng.random() < 0.5 else 1.0
    lobe_off = np.array([0.05 * ew * mirror, 0.43 * eh])

    def to_img(p):
        return rot2(np.asarray(p, float) - lobe_off, tilt) + anchor_target

    up = rot2(np.array([0.0, 1.0]), tilt)
    d = ImageDraw.Draw(img)
    # head side / cheek / neck
    d.polygon(ellipse_polygon(to_img([-1.6 * ew * mirror, -0.1 * eh]), 2.2 * ew, 1.6 * eh, up), fill=skin)
    d.polygon(capsule_polygon(to_img([-0.6 * ew * mirror, 0.6 * eh]), to_img([-0.4 * ew * mirror, 3 * eh]), 1.1 * ew),
              fill=shade(skin, 0.95))
    # hair mass on top / back
    d.polygon(ellipse_polygon(to_img([-0.4 * ew * mirror, -1.1 * eh]), 2.6 * ew, 0.75 * eh, rot2(up, 90)), fill=hair_c)
    # ear
    d.polygon(ellipse_polygon(to_img([0, 0]), eh / 2 + 0.05 * ew, ew / 2 + 0.05 * ew, up), fill=edge)
    d.polygon(ellipse_polygon(to_img([0, 0]), eh / 2, ew / 2, up), fill=jitter_color(rng, shade(skin, 1.02), 5))
    d.polygon(ellipse_polygon(to_img([0, 0.36 * eh]), 0.17 * eh, 0.26 * ew, up), fill=jitter_color(rng, skin, 4))  # lobe
    d.line(ellipse_polygon(to_img([0.04 * ew * mirror, -0.05 * eh]), 0.36 * eh, 0.36 * ew, up, n=40)[:30],
           fill=shade(skin, 0.8), width=max(1, int(0.04 * ew)))  # helix rim
    d.polygon(ellipse_polygon(to_img([-0.06 * ew * mirror, 0.05 * eh]), 0.18 * eh, 0.17 * ew, up),
              fill=shade(skin, 0.72))  # concha
    anchor = anchor_target.copy()

    hair_layer = None
    hair_meta = {}
    if hair_lock:
        hair_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        hd = ImageDraw.Draw(hair_layer)
        through = anchor + np.array([0, 1.0]) * rng.uniform(0.15, 0.35) * ew
        ang = math.radians(90 + rng.choice([-1, 1]) * rng.uniform(30, 60))
        dv = unit(ang)
        n_str = int(rng.integers(4, 8))
        thick = rng.uniform(0.18, 0.28) * ew
        for k in range(n_str):
            off = (k / max(1, n_str - 1) - 0.5) * thick
            nrm = np.array([-dv[1], dv[0]])
            pts = []
            for s in np.linspace(-1.2, 1.2, 24):
                p = through + dv * s * eh + nrm * (off + 0.08 * ew * math.sin(3 * s + k))
                pts.append(tuple(p))
            hd.line(pts, fill=jitter_color(rng, hair_c, 15) + (255,), width=max(2, int(thick / n_str * 1.6)),
                    joint="curve")
        hair_meta = {"hair_lock_angle_deg": round(math.degrees(ang), 2)}

    return Scene(img, "earring", anchor, np.array([0.0, 1.0]), float(0.52 * ew), None, hair_layer,
                 meta={"ear_tilt_deg": round(float(tilt), 2), "mirrored": bool(mirror < 0), **hair_meta})


# ----------------------------------------------------------------------------- accessories
def _arc(c, a, b, vmaj, vmin, t0, t1, n=40):
    return [tuple(c + a * math.cos(t) * vmaj + b * math.sin(t) * vmin) for t in np.linspace(t0, t1, n)]


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Tight pixel box (x0, y0, x1, y1), exclusive max, around a boolean mask; None if empty."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def render_ring(rng, scene: Scene, offset_px: np.ndarray, scale: float, rot_deg: float,
                occlusion_on: bool, style: dict, return_mask: bool = False):
    """Ring = elliptical band across the finger. The back half (proximal side) must be hidden
    by the finger; with occlusion off it is drawn on top of the finger.

    With ``return_mask`` also returns the accessory's full extent (front + back band, before occlusion)
    as a boolean mask: this is where a localising judge should put its box."""
    W = scene.image.size[0]
    fw = scene.ref_px
    c = scene.anchor + offset_px
    v = np.array([-scene.axis[1], scene.axis[0]])  # across the finger
    vmaj = rot2(v, rot_deg)
    vmin = rot2(scene.axis, rot_deg)
    a = 0.6 * fw * scale
    b = a * style["tilt_ratio"]
    band = max(2, int(style["band"] * fw * scale))
    base, hi, lo = METALS[style["metal"]]

    back = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    front = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    db, df = ImageDraw.Draw(back), ImageDraw.Draw(front)
    back_pts = _arc(c, a, b, vmaj, vmin, math.pi, 2 * math.pi)
    front_pts = _arc(c, a, b, vmaj, vmin, 0, math.pi)
    db.line(back_pts, fill=shade(base, 0.7) + (255,), width=band, joint="curve")
    df.line(front_pts, fill=lo + (255,), width=band + 2, joint="curve")
    df.line(front_pts, fill=base + (255,), width=band, joint="curve")
    df.line(_arc(c, a, b * 1.05, vmaj, vmin, 0.4, 1.4), fill=hi + (255,), width=max(1, band // 3), joint="curve")
    if style["gem"] is not None:
        g = c + b * vmin  # front-most point of the band
        r = band * 1.25
        df.ellipse([g[0] - r, g[1] - r, g[0] + r, g[1] + r], fill=lo + (255,))
        df.ellipse([g[0] - r * 0.8, g[1] - r * 0.8, g[0] + r * 0.8, g[1] + r * 0.8], fill=style["gem"] + (255,))
        df.ellipse([g[0] - r * 0.3, g[1] - r * 0.5, g[0], g[1] - r * 0.2], fill=(255, 255, 255, 220))

    out = scene.image.convert("RGBA")
    if not occlusion_on:
        out = Image.alpha_composite(out, back)
    else:
        ba = np.asarray(back).copy()
        if scene.occluder_mask is not None:
            ba[scene.occluder_mask, 3] = 0
        out = Image.alpha_composite(out, Image.fromarray(ba))
    out = Image.alpha_composite(out, front)
    if return_mask:
        extent = (np.asarray(back)[..., 3] > 0) | (np.asarray(front)[..., 3] > 0)
        return out.convert("RGB"), extent
    return out.convert("RGB")


def render_earring(rng, scene: Scene, offset_px: np.ndarray, scale: float, rot_deg: float,
                   occlusion_on: bool, style: dict, return_mask: bool = False):
    """Earring hanging from the lobe piercing. rot_deg swings the pendant away from gravity.
    occlusion_on: an existing hair lock is composited above the earring (correct)."""
    W = scene.image.size[0]
    ref = scene.ref_px
    c = scene.anchor + offset_px
    down = rot2(scene.axis, rot_deg)
    base, hi, lo = METALS[style["metal"]]
    layer = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    s = scale
    stud_r = 0.17 * ref * s
    kind = style["earring"]
    if kind == "hoop":
        R = 0.55 * ref * s
        hc = c + down * R
        pts = ellipse_polygon(hc, R, R * 0.55, down, n=60)
        pts.append(pts[0])
        d.line(pts, fill=lo + (255,), width=max(2, int(0.12 * ref * s)) + 2, joint="curve")
        d.line(pts, fill=base + (255,), width=max(2, int(0.12 * ref * s)), joint="curve")
        d.line(ellipse_polygon(hc, R, R * 0.55, down, n=60)[5:14], fill=hi + (255,),
               width=max(1, int(0.04 * ref * s)))
    else:
        d.ellipse([c[0] - stud_r, c[1] - stud_r, c[0] + stud_r, c[1] + stud_r], fill=lo + (255,))
        d.ellipse([c[0] - stud_r * 0.8, c[1] - stud_r * 0.8, c[0] + stud_r * 0.8, c[1] + stud_r * 0.8],
                  fill=(style["gem"] or base) + (255,))
        if kind == "drop":
            L = 0.9 * ref * s
            p_end = c + down * L
            d.line([tuple(c), tuple(p_end)], fill=base + (255,), width=max(2, int(0.06 * ref * s)))
            pr = 0.28 * ref * s
            pc = p_end + down * pr
            d.polygon(ellipse_polygon(pc, pr * 1.3, pr, down), fill=lo + (255,))
            d.polygon(ellipse_polygon(pc, pr * 1.1, pr * 0.82, down), fill=(style["gem"] or hi) + (255,))
        hl = c - np.array([stud_r * 0.3, stud_r * 0.3])
        d.ellipse([hl[0] - stud_r * 0.25, hl[1] - stud_r * 0.25, hl[0] + stud_r * 0.25, hl[1] + stud_r * 0.25],
                  fill=(255, 255, 255, 200))

    out = scene.image.convert("RGBA")
    if scene.hair_layer is not None and not occlusion_on:
        out = Image.alpha_composite(out, scene.hair_layer)
        out = Image.alpha_composite(out, layer)
    else:
        out = Image.alpha_composite(out, layer)
        if scene.hair_layer is not None:
            out = Image.alpha_composite(out, scene.hair_layer)
    if return_mask:
        return out.convert("RGB"), np.asarray(layer)[..., 3] > 0
    return out.convert("RGB")


# ----------------------------------------------------------------------------- shoes (side view)
SHOE_COLORS = [(30, 30, 35), (240, 240, 240), (150, 30, 40), (40, 70, 140), (120, 80, 50), (60, 120, 70),
               (200, 170, 120)]
TROUSER_COLORS = [(40, 50, 80), (30, 30, 30), (110, 100, 90), (70, 90, 120), (150, 130, 100), (90, 40, 40)]

# Canonical foot / shoe outlines in units of foot length; x = heel->toe, y down, (0, 0) = sole midpoint.
_FOOT = [(-0.5, 0.0), (0.42, 0.0), (0.5, -0.03), (0.47, -0.08), (0.05, -0.2), (-0.15, -0.33), (-0.4, -0.31),
         (-0.52, -0.08)]
_SHOE_UPPER = [(-0.54, 0.02), (0.56, 0.02), (0.57, -0.06), (0.5, -0.13), (0.12, -0.25), (-0.1, -0.38),
               (-0.47, -0.38), (-0.57, -0.16)]


def _foot_map(anchor, tilt_deg: float, mirror: float, length: float, extra_rot: float = 0.0):
    def f(p):
        q = np.array([mirror * p[0], p[1]]) * length
        r = rot2(rot2(q, tilt_deg), extra_rot) + anchor
        return float(r[0]), float(r[1])
    return f


def draw_foot(rng, W: int, anchor_target: np.ndarray) -> Scene:
    """Side view of a lower leg and bare foot on a floor line. The trouser hem is a separate layer
    that must be composited *above* the shoe (its collar sits under the hem)."""
    img = background(rng, W)
    skin = jitter_color(rng, SKIN_TONES[int(rng.integers(len(SKIN_TONES)))])
    trouser = jitter_color(rng, TROUSER_COLORS[int(rng.integers(len(TROUSER_COLORS)))], 10)
    L = rng.uniform(0.36, 0.44) * W
    tilt = rng.uniform(-12, 12)
    mirror = -1.0 if rng.random() < 0.5 else 1.0
    to_img = _foot_map(anchor_target, tilt, mirror, L)
    d = ImageDraw.Draw(img)
    floor_dir = rot2(np.array([1.0, 0.0]), tilt)
    p0 = anchor_target + floor_dir * 2 * W + rot2(np.array([0.0, 0.02 * L]), tilt)
    p1 = anchor_target - floor_dir * 2 * W + rot2(np.array([0.0, 0.02 * L]), tilt)
    d.line([tuple(p0), tuple(p1)], fill=shade(tuple(int(x) for x in rng.integers(60, 200, 3)), 0.8),
           width=max(1, int(0.01 * W)))
    d.polygon(capsule_polygon(to_img((-0.28, -0.3)), to_img((-0.24, -2.0)), 0.15 * L), fill=shade(skin, 0.95))  # shin
    d.polygon([to_img(p) for p in _FOOT], fill=skin)
    d.polygon(ellipse_polygon(to_img((0.44, -0.05)), 0.05 * L, 0.03 * L, rot2(floor_dir, 0)), fill=shade(skin, 0.85))
    # trouser leg (cover layer): bottom hem sits just below the shoe collar height
    hem_y = -rng.uniform(0.3, 0.34)
    hem = Image.new("RGBA", img.size, (0, 0, 0, 0))
    hd = ImageDraw.Draw(hem)
    w = rng.uniform(0.2, 0.24)
    hd.polygon([to_img(p) for p in [(-0.27 - w, hem_y), (-0.27 + w, hem_y), (-0.22 + w * 0.9, -2.2),
                                    (-0.22 - w * 0.9, -2.2)]], fill=trouser + (255,))
    hd.line([to_img((-0.27 - w, hem_y)), to_img((-0.27 + w, hem_y))], fill=shade(trouser, 0.7) + (255,),
            width=max(2, int(0.012 * L)))
    axis = rot2(np.array([mirror, 0.0]), tilt)
    return Scene(img, "shoe", anchor_target.copy(), axis, float(0.3 * L), None, hem,
                 meta={"floor_tilt_deg": round(float(tilt), 2), "mirrored": bool(mirror < 0),
                       "foot_length_px": round(float(L), 2), "hem_y": round(float(hem_y), 3)})


def render_shoe(rng, scene: Scene, offset_px: np.ndarray, scale: float, rot_deg: float,
                occlusion_on: bool, style: dict, return_mask: bool = False):
    """Shoe drawn over the foot. occlusion_on: the trouser hem is composited above the shoe collar (correct);
    off: the collar is drawn over the trouser."""
    W = scene.image.size[0]
    L = scene.meta["foot_length_px"] * scale
    mirror = -1.0 if scene.meta["mirrored"] else 1.0
    c = scene.anchor + offset_px
    to_img = _foot_map(c, scene.meta["floor_tilt_deg"], mirror, L, rot_deg)
    upper = tuple(style["shoe_color"])
    sole = tuple(style["sole_color"])
    layer = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.polygon([to_img(p) for p in _SHOE_UPPER], fill=shade(upper, 0.75) + (255,))
    d.polygon([to_img((x * 0.97, y * 0.95 - 0.005)) for x, y in _SHOE_UPPER], fill=upper + (255,))
    d.line([to_img((-0.55, 0.0)), to_img((0.56, 0.0))], fill=sole + (255,), width=max(2, int(0.05 * L)))
    for k in range(4):  # laces
        x = 0.02 - 0.07 * k
        d.line([to_img((x + 0.03, -0.2 - 0.03 * k)), to_img((x - 0.04, -0.27 - 0.03 * k))],
               fill=shade(sole, 0.9) + (255,), width=max(1, int(0.012 * L)))
    d.line([to_img((-0.47, -0.37)), to_img((-0.1, -0.37))], fill=shade(upper, 0.55) + (255,),
           width=max(1, int(0.02 * L)))  # collar edge
    out = scene.image.convert("RGBA")
    if scene.hair_layer is not None and not occlusion_on:
        out = Image.alpha_composite(Image.alpha_composite(out, scene.hair_layer), layer)
    else:
        out = Image.alpha_composite(out, layer)
        if scene.hair_layer is not None:
            out = Image.alpha_composite(out, scene.hair_layer)
    if return_mask:
        return out.convert("RGB"), np.asarray(layer)[..., 3] > 0
    return out.convert("RGB")


def finish(rng, img: Image.Image, size: int) -> tuple[Image.Image, dict]:
    """Downsample + photometric domain randomisation. Returns image and params used."""
    img = img.resize((size, size), Image.LANCZOS)
    arr = np.asarray(img).astype(np.float32)
    gain = rng.uniform(0.8, 1.2)
    bias = rng.uniform(-20, 20)
    warm = rng.uniform(-10, 10)
    arr = arr * gain + bias
    arr[..., 0] += warm
    arr[..., 2] -= warm
    arr += rng.normal(0, rng.uniform(0, 5), arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    blur = float(rng.uniform(0, 0.8))
    if blur > 0.2:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    return img, {"gain": round(float(gain), 3), "bias": round(float(bias), 2), "blur": round(blur, 3)}
