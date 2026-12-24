"""Shared defect taxonomy, judge prompt, target formatting and robust output parsing.

Every judge (fine-tuned VLM, zero-shot VLM, in-context VLM, CNN) is reduced to the same structure:

    {"verdict": "pass" | "fail", "defects": [<defect>, ...], "reason": "<short text>"}

Localised variant (schema v2, the default training target since the localisation upgrade):

    {"verdict": "fail", "defects": [...], "bbox": [x0, y0, x1, y1], "reason": "..."}

``bbox`` is the defective accessory's box in integer coordinates normalised to 0..1000 of the image
width/height (``null`` for a pass). A 0..1000 grid keeps targets short and resolution independent.
The 3-key form stays fully valid, so older predictions and judges without localisation still parse.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

# Canonical, ordered defect taxonomy. Order matters (label vectors, tables).
DEFECTS: tuple[str, ...] = (
    "floating_offset",   # ring off the finger / earring not on the lobe
    "wrong_scale",       # accessory too large or too small for the anchor
    "wrong_rotation",    # band not perpendicular to finger / pendant not hanging with gravity
    "missing_occlusion", # part that should be hidden (behind finger / under hair) is drawn on top
)
VERDICTS: tuple[str, ...] = ("pass", "fail")

DEFECT_DESCRIPTIONS: dict[str, str] = {
    "floating_offset": "the accessory is displaced from its anchor (ring floating off the finger, earring not on the ear lobe, shoe not on the foot)",
    "wrong_scale": "the accessory is clearly too large or too small for the finger / ear / foot",
    "wrong_rotation": "the accessory is rotated wrongly (ring band not across the finger, earring pendant not hanging down, shoe sole not along the foot)",
    "missing_occlusion": "a part that should be hidden is drawn on top (back of the ring band visible through the finger, earring drawn over hair, shoe collar drawn over the trouser hem)",
}

# Synonyms that small models commonly emit -> canonical name.
_SYNONYMS: dict[str, str] = {
    "offset": "floating_offset", "floating": "floating_offset", "floating_ring": "floating_offset",
    "misaligned": "floating_offset", "misalignment": "floating_offset", "not_on_lobe": "floating_offset",
    "earring_not_on_lobe": "floating_offset", "position": "floating_offset", "displaced": "floating_offset",
    "scale": "wrong_scale", "size": "wrong_scale", "wrong_size": "wrong_scale", "too_big": "wrong_scale",
    "too_small": "wrong_scale", "too_large": "wrong_scale",
    "rotation": "wrong_rotation", "orientation": "wrong_rotation", "wrong_orientation": "wrong_rotation",
    "tilt": "wrong_rotation", "rotated": "wrong_rotation",
    "occlusion": "missing_occlusion", "no_occlusion": "missing_occlusion", "occlusion_missing": "missing_occlusion",
    "missing_finger_occlusion": "missing_occlusion", "depth": "missing_occlusion", "depth_order": "missing_occlusion",
}

BBOX_SCALE = 1000  # bbox coordinates are integers in [0, BBOX_SCALE]

JUDGE_PROMPT_CLS = (
    "You are TryOn-Judge, a strict quality inspector for virtual try-on renders of accessories "
    "(rings on fingers, earrings on ears). Inspect the image and decide whether the accessory is "
    "rendered plausibly.\n\nDefect types:\n"
    + "\n".join(f"- {k}: {v}" for k, v in DEFECT_DESCRIPTIONS.items())
    + "\n\nAnswer with ONLY a JSON object, no markdown, in exactly this form:\n"
    '{"verdict": "pass" or "fail", "defects": [zero or more of '
    + ", ".join(f'"{d}"' for d in DEFECTS)
    + '], "reason": "one short sentence"}\n'
    'Use "pass" with an empty defects list when the render looks correct.'
)

JUDGE_PROMPT = (
    "You are TryOn-Judge, a strict quality inspector for virtual try-on renders of accessories "
    "(rings on fingers, earrings on ears, shoes on feet). Inspect the image and decide whether the accessory is "
    "rendered plausibly.\n\nDefect types:\n"
    + "\n".join(f"- {k}: {v}" for k, v in DEFECT_DESCRIPTIONS.items())
    + "\n\nAnswer with ONLY a JSON object, no markdown, in exactly this form:\n"
    '{"verdict": "pass" or "fail", "defects": [zero or more of '
    + ", ".join(f'"{d}"' for d in DEFECTS)
    + '], "bbox": [x0, y0, x1, y1] or null, "reason": "one short sentence"}\n'
    f"bbox is the box around the defective accessory, in integers from 0 to {BBOX_SCALE} relative to the image "
    "width and height (0,0 = top-left). "
    'Use "pass" with an empty defects list and "bbox": null when the render looks correct.'
)


def canonical_defect(name: str) -> str | None:
    key = re.sub(r"[^a-z]+", "_", str(name).strip().lower()).strip("_")
    if key in DEFECTS:
        return key
    return _SYNONYMS.get(key)


def sort_defects(defects) -> list[str]:
    s = set(defects)
    return [d for d in DEFECTS if d in s]


_NO_BBOX = object()


def build_target(defects, reason: str, bbox=_NO_BBOX) -> str:
    """Serialise the training target (compact, canonical key order).

    Without ``bbox`` the classic 3-key target is produced. With ``bbox`` (a 4-int list or None) the
    localised v2 target is produced; the box is dropped (set to null) for a pass.
    """
    defects = sort_defects(defects)
    obj = {"verdict": "fail" if defects else "pass", "defects": defects}
    if bbox is not _NO_BBOX:
        obj["bbox"] = [int(round(v)) for v in bbox] if (defects and bbox is not None) else None
    obj["reason"] = reason
    return json.dumps(obj, ensure_ascii=False)


def normalise_bbox(box, width: float, height: float) -> list[int] | None:
    """Pixel box (x0, y0, x1, y1) -> clipped integer box on the 0..BBOX_SCALE grid (None if empty)."""
    if box is None:
        return None
    x0, y0, x1, y1 = (float(v) for v in box)
    out = [x0 / width * BBOX_SCALE, y0 / height * BBOX_SCALE, x1 / width * BBOX_SCALE, y1 / height * BBOX_SCALE]
    out = [int(round(min(BBOX_SCALE, max(0.0, v)))) for v in out]
    if out[2] <= out[0] or out[3] <= out[1]:
        return None
    return out


def bbox_iou(a, b) -> float:
    """IoU of two (x0, y0, x1, y1) boxes; 0.0 if either is missing or degenerate."""
    if a is None or b is None:
        return 0.0
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])  # noqa: E731
    union = area(a) + area(b) - inter
    return float(inter / union) if union > 0 else 0.0


def _coerce_bbox(v) -> tuple[list[float] | None, bool]:
    """Parse a judge's bbox field. Returns (box or None, was_strictly_valid)."""
    if v is None:
        return None, True
    if isinstance(v, dict):  # {"x0":..} / {"x_min":..} / {"bbox_2d": [...]}
        if "bbox_2d" in v:
            return _coerce_bbox(v["bbox_2d"])[0], False
        keys = [("x0", "y0", "x1", "y1"), ("x_min", "y_min", "x_max", "y_max"), ("left", "top", "right", "bottom")]
        for ks in keys:
            if all(k in v for k in ks):
                return _coerce_bbox([v[k] for k in ks])[0], False
        return None, False
    if isinstance(v, str):
        nums = re.findall(r"-?\d+(?:\.\d+)?", v)
        return (_coerce_bbox([float(x) for x in nums])[0] if len(nums) == 4 else None), False
    if isinstance(v, (list, tuple)) and len(v) == 1 and isinstance(v[0], (list, tuple)):
        return _coerce_bbox(v[0])[0], False
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        return None, False
    try:
        box = [float(x) for x in v]
    except (TypeError, ValueError):
        return None, False
    strict = all(isinstance(x, int) and not isinstance(x, bool) for x in v)
    if all(0.0 <= x <= 1.0 for x in box) and not strict:  # model answered in 0..1 fractions
        box = [x * BBOX_SCALE for x in box]
        strict = False
    box = [min(float(BBOX_SCALE), max(0.0, x)) for x in box]
    if box[0] > box[2]:
        box[0], box[2], strict = box[2], box[0], False
    if box[1] > box[3]:
        box[1], box[3], strict = box[3], box[1], False
    if box[2] - box[0] <= 0 or box[3] - box[1] <= 0:
        return None, False
    return box, strict


def defects_to_vector(defects) -> list[int]:
    s = set(defects)
    return [1 if d in s else 0 for d in DEFECTS]


def vector_to_defects(vec) -> list[str]:
    return [d for d, v in zip(DEFECTS, vec) if v]


@dataclass
class ParsedJudgement:
    strict_valid: bool            # raw text was exactly one JSON object with a valid schema
    valid: bool                   # something usable was recovered (possibly after repair)
    verdict: str | None = None
    defects: list[str] = field(default_factory=list)
    reason: str = ""
    errors: list[str] = field(default_factory=list)
    bbox: list[float] | None = None   # 0..BBOX_SCALE grid; None = not given / pass

    def to_dict(self) -> dict[str, Any]:
        return {"strict_valid": self.strict_valid, "valid": self.valid, "verdict": self.verdict,
                "defects": self.defects, "bbox": self.bbox, "reason": self.reason, "errors": self.errors}


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def _first_json_object(text: str) -> str | None:
    """Return the first balanced {...} substring (string-literal aware)."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        quote = ""
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == quote:
                    in_str = False
            elif c in ('"', "'"):
                in_str, quote = True, c
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        start = text.find("{", start + 1)
    return None


def _lenient_loads(s: str) -> Any:
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    t = re.sub(r",\s*([}\]])", r"\1", s)            # trailing commas
    t = re.sub(r"(?<![\w\"])'([^'\n]*)'", r'"\1"', t)  # single-quoted strings
    t = re.sub(r"([{,]\s*)([A-Za-z_]\w*)\s*:", r'\1"\2":', t)  # unquoted keys
    t = t.replace("True", "true").replace("False", "false").replace("None", "null")
    return json.loads(t)


def parse_judgement(text: str) -> ParsedJudgement:
    """Parse a judge's raw output. Never raises.

    strict_valid: the stripped output is a single JSON object, keys verdict/defects/reason,
    verdict in VERDICTS, every defect canonical, and verdict consistent with defects.
    valid: a verdict could be recovered (after fence stripping, repair, synonym mapping).
    """
    errors: list[str] = []
    raw = (text or "").strip()
    strict_ok = True
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("not an object")
    except Exception:
        strict_ok = False
        candidate = None
        m = _FENCE.search(raw)
        if m:
            candidate = _first_json_object(m.group(1))
        if candidate is None:
            candidate = _first_json_object(raw)
        obj = None
        if candidate is not None:
            try:
                obj = _lenient_loads(candidate)
            except Exception as e:  # noqa: BLE001
                errors.append(f"json_error: {e}")
        if not isinstance(obj, dict):
            # last resort: keyword scrape so a verdict may still be recovered
            low = raw.lower()
            verdict = None
            if re.search(r"\bfail(ed|s)?\b", low):
                verdict = "fail"
            elif re.search(r"\bpass(ed|es)?\b", low):
                verdict = "pass"
            defects = sort_defects(d for d in DEFECTS if d in low)
            if verdict is None:
                errors.append("no_json_object")
                return ParsedJudgement(False, False, None, [], "", errors)
            errors.append("keyword_fallback")
            if defects and verdict == "pass":
                verdict = "fail"
            return ParsedJudgement(False, True, verdict, defects, "", errors)

    if set(obj.keys()) not in ({"verdict", "defects", "reason"}, {"verdict", "defects", "bbox", "reason"}):
        strict_ok = False
        errors.append(f"keys={sorted(obj.keys())}")

    verdict = str(obj.get("verdict", "")).strip().lower() if obj.get("verdict") is not None else ""
    if verdict not in VERDICTS:
        strict_ok = False
        errors.append(f"bad_verdict={verdict!r}")
        verdict = {"ok": "pass", "good": "pass", "correct": "pass", "bad": "fail",
                   "defective": "fail", "reject": "fail"}.get(verdict, "")

    raw_defects = obj.get("defects", [])
    if isinstance(raw_defects, str):
        strict_ok = False
        raw_defects = [p for p in re.split(r"[,;]", raw_defects) if p.strip()]
    if not isinstance(raw_defects, list):
        strict_ok = False
        raw_defects = []
    defects: list[str] = []
    for d in raw_defects:
        c = canonical_defect(d if not isinstance(d, dict) else d.get("type", ""))
        if c is None:
            strict_ok = False
            errors.append(f"unknown_defect={d!r}")
        else:
            if c != d:
                strict_ok = False
            defects.append(c)
    defects = sort_defects(defects)

    if not verdict:
        verdict = "fail" if defects else ""
    if verdict == "pass" and defects:
        strict_ok = False
        errors.append("inconsistent_pass_with_defects")
        verdict = "fail"
    if verdict == "fail" and not defects:
        errors.append("fail_without_defect_type")  # allowed, but noted

    reason = obj.get("reason", "")
    if not isinstance(reason, str):
        strict_ok = False
        reason = str(reason)

    bbox = None
    for key in ("bbox", "box", "bbox_2d", "region"):
        if key in obj:
            bbox, ok = _coerce_bbox(obj[key])
            if not ok or key != "bbox":
                strict_ok = False
                errors.append(f"bbox_repaired_or_invalid={obj[key]!r}")
            break
    if verdict == "pass" and bbox is not None:
        errors.append("pass_with_bbox_ignored")  # a box on a pass carries no meaning
        strict_ok = False
        bbox = None

    valid = verdict in VERDICTS
    return ParsedJudgement(strict_ok and valid, valid, verdict or None, defects, reason, errors, bbox)
