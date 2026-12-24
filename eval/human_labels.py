"""Human label CSV format (one row per image) and loader.

    id,image,verdict,floating_offset,wrong_scale,wrong_rotation,missing_occlusion,labeler,notes
    0-000012,images/000012.jpg,fail,0,0,0,1,aishwarya,"back of band visible"

``verdict`` is pass|fail|skip (skip = unsure; dropped from metrics). Defect columns are 0/1.
For real try-on frames, ``id`` is the file stem and ``image`` the path you labelled.
"""
from __future__ import annotations

import csv
from pathlib import Path

from core.schema import DEFECTS

FIELDS = ["id", "image", "verdict", *DEFECTS, "labeler", "notes"]


def read_human_labels(path: str | Path) -> list[dict]:
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            v = (row.get("verdict") or "").strip().lower()
            if v not in ("pass", "fail"):
                continue
            defects = [d for d in DEFECTS if str(row.get(d, "0")).strip() in ("1", "true", "yes", "y")]
            if v == "pass" and defects:
                raise ValueError(f"row {row['id']}: verdict pass but defects {defects}")
            out.append({"id": row["id"], "image": row.get("image", ""), "verdict": v, "defects": defects,
                        "labeler": row.get("labeler", ""), "notes": row.get("notes", "")})
    return out


def append_row(path: str | Path, row: dict) -> None:
    p = Path(path)
    new = not p.exists() or p.stat().st_size == 0
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})
