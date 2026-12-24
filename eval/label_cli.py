"""Tiny terminal labelling tool -> human labels CSV (resumable).

    python -m eval.label_cli --images real_frames/ --out labels/human.csv --labeler aishwarya --show
    python -m eval.label_cli --data data/synth --split test --limit 100 --out labels/human_synth.csv

Keys per image:  p = pass | o s r c = defects (offset, scale, rotation, occlusion; combine e.g. "or")
                 ? = skip/unsure | q = quit.  Optional free-text note after '#':  "o # ring hovers"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from core.schema import DEFECTS
from eval.human_labels import append_row, read_human_labels

KEYMAP = {"o": "floating_offset", "s": "wrong_scale", "r": "wrong_rotation", "c": "missing_occlusion"}


def parse_answer(ans: str) -> tuple[str | None, list[str], str]:
    """Returns (verdict | None for quit | 'skip', defects, note). Raises ValueError on bad input."""
    ans = ans.strip()
    note = ""
    if "#" in ans:
        ans, note = ans.split("#", 1)
        ans, note = ans.strip(), note.strip()
    a = ans.lower().replace(" ", "").replace(",", "")
    if a == "q":
        return None, [], note
    if a in ("?", "skip"):
        return "skip", [], note
    if a == "p":
        return "pass", [], note
    if not a or any(ch not in KEYMAP for ch in a):
        raise ValueError(f"unrecognised answer {ans!r}")
    defects = [d for d in DEFECTS if d in {KEYMAP[ch] for ch in a}]
    return "fail", defects, note


def collect_items(args) -> list[tuple[str, str]]:
    if args.images:
        files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
        return [(p.stem, str(p)) for p in files]
    from baseline.data import load_split
    recs = load_split(args.data, args.split)
    if args.limit:
        recs = recs[:args.limit]
    return [(r["id"], r["_abs_image"]) for r in recs]


def main(argv=None, input_fn=input):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images")
    ap.add_argument("--data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labeler", default="")
    ap.add_argument("--show", action="store_true", help="open each image in the system viewer (PIL.Image.show)")
    args = ap.parse_args(argv)
    if not args.images and not args.data:
        ap.error("--images or --data required")

    done = set()
    if Path(args.out).exists():
        import csv
        with open(args.out, newline="") as f:
            done = {r["id"] for r in csv.DictReader(f)}
    items = [it for it in collect_items(args) if it[0] not in done]
    print(f"{len(done)} already labelled, {len(items)} to go. Keys: p | o s r c | ? | q", file=sys.stderr)
    n = 0
    for rid, path in items:
        if args.show:
            from PIL import Image
            Image.open(path).show()
        while True:
            try:
                verdict, defects, note = parse_answer(input_fn(f"[{rid}] {path} > "))
                break
            except ValueError as e:
                print(e, file=sys.stderr)
        if verdict is None:
            break
        append_row(args.out, {"id": rid, "image": path, "verdict": verdict, "labeler": args.labeler, "notes": note,
                              **{d: int(d in defects) for d in DEFECTS}})
        n += 1
    print(f"saved {n} labels -> {args.out} ({len(read_human_labels(args.out)) if Path(args.out).exists() else 0} usable)",
          file=sys.stderr)
    return n


if __name__ == "__main__":
    main()
