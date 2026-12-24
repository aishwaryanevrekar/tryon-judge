"""Exact counterfactual twins for in-context demos (ArtifactLens-style "visually similar, opposite label").

For every defective frame of a split, re-render the *same* frame (same seed/index, so the same hand or ear,
background, style and photometrics) with the perturbation removed. The result is a clean twin that differs
from the defective frame only in the defect, which is the strongest possible counterfactual demo.

    python -m synth.counterfactuals --data data/synth --split train            # -> data/synth/counterfactuals/

Writes ``<data>/counterfactuals/images/<idx>_cf.jpg`` and ``<data>/counterfactuals/<split>.jsonl`` whose records
have the same layout as the dataset's, plus ``counterfactual_of`` = id of the defective original.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from synth.generate import CLEAN_OVERRIDE, GenConfig, PhotoPool, Thresholds, generate_one, make_record


def config_from_meta(meta: dict) -> GenConfig:
    c = dict(meta["config"])
    c["thresholds"] = Thresholds(**c.get("thresholds", {}))
    for k in ("split", "jpeg_quality"):
        if k in c:
            c[k] = tuple(c[k])
    known = {f.name for f in fields(GenConfig)}
    return GenConfig(**{k: v for k, v in c.items() if k in known})


def make_counterfactuals(data: str | Path, split: str = "train", limit: int | None = None) -> Path:
    data = Path(data)
    meta = json.loads((data / "meta.json").read_text())
    cfg = config_from_meta(meta)
    photos = PhotoPool.from_folder(meta["photos_dir"]) if meta.get("photos_dir") else None
    out = data / "counterfactuals"
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for line in open(data / f"{split}.jsonl"):
        rec = json.loads(line)
        if rec["verdict"] != "fail":
            continue
        idx = int(rec["id"].rsplit("-", 1)[1])
        img, params = generate_one(idx, cfg, photos, override=CLEAN_OVERRIDE)
        rel = f"counterfactuals/images/{idx:06d}_cf.jpg"
        img.save(data / rel, quality=params["jpeg_quality"])
        cf = make_record(idx, rel, params, cfg, split)
        cf["id"] = rec["id"] + "-cf"
        cf["counterfactual_of"] = rec["id"]
        rows.append(cf)
        if limit and len(rows) >= limit:
            break
    with open(out / f"{split}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return out / f"{split}.jsonl"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    print(make_counterfactuals(a.data, a.split, a.limit))


if __name__ == "__main__":
    main()
