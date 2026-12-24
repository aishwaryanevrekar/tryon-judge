"""Hard-negative preference pairs for an optional DPO step after SFT (TRL ``DPOTrainer``).

Recipe (notebook section "Optional: hard-negative DPO"):
1. Generate a *hard* split the SFT model never saw: ``python -m synth.generate --difficulty hard --seed 7 ...``
   (smaller offset / scale / rotation gaps -> few-pixel defects).
2. Score it with the SFT model -> predictions JSONL (``--eval-preds`` of the training script).
3. ``build_pairs`` keeps the frames the model got **wrong** and pairs (chosen = gold JSON, rejected = the model's
   own wrong JSON). Those are on-policy hard negatives, which is what makes DPO useful here.
4. Optionally top up with ``near_miss`` negatives (gold JSON with one defect flipped, or box shifted off the
   accessory) when the model makes too few mistakes.

Output rows follow TRL's conversational vision preference format::

    {"images": [<path>], "prompt": [user turn], "chosen": [assistant turn], "rejected": [assistant turn]}

Pure Python, no GPU or TRL import here, so it is unit-tested on CPU.

    python -m train.dpo_pairs --data data/hard --preds preds/sft_on_hard.jsonl --out data/hard/dpo_pairs.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from core.schema import BBOX_SCALE, DEFECTS, JUDGE_PROMPT, build_target, parse_judgement


def _prompt_text(rec: dict) -> str:
    try:
        return next(c["text"] for c in rec["messages"][0]["content"] if c.get("type") == "text")
    except (KeyError, IndexError, StopIteration):
        return JUDGE_PROMPT


def is_wrong(gold: dict, parsed: dict, iou_min: float = 0.5) -> bool:
    """A prediction is a hard negative if verdict or defect set differs, or (gold has a box) the box misses."""
    from core.schema import bbox_iou

    if not parsed.get("valid") or parsed.get("verdict") != gold["verdict"]:
        return True
    if sorted(parsed.get("defects") or []) != sorted(gold["defects"]):
        return True
    if gold.get("bbox") and gold["verdict"] == "fail":
        return bbox_iou(gold["bbox"], parsed.get("bbox")) < iou_min
    return False


def near_miss(gold: dict, rng: random.Random) -> str:
    """A plausible-but-wrong JSON answer for ``gold``: flip one defect, or move the box off the accessory."""
    defects = list(gold["defects"])
    has_box = '"bbox"' in gold.get("target", "")
    if has_box and gold.get("bbox") and rng.random() < 0.3:
        x0, y0, x1, y1 = gold["bbox"]
        w = x1 - x0
        dx = (w + 20) * (1 if x1 + w + 20 <= BBOX_SCALE else -1)
        box = [min(BBOX_SCALE, max(0, v)) for v in (x0 + dx, y0, x1 + dx, y1)]
        return build_target(defects, "The accessory looks displaced.", box)
    d = rng.choice(DEFECTS)
    defects = [x for x in defects if x != d] if d in defects else defects + [d]
    reason = "The render looks plausible." if not defects else f"Looks like {', '.join(defects)}."
    return build_target(defects, reason, gold.get("bbox")) if has_box else build_target(defects, reason)


def build_pairs(gold_records: list[dict], pred_rows: list[dict], data_dir: str | Path,
                min_pairs: int = 0, seed: int = 0) -> list[dict]:
    data_dir = Path(data_dir)
    preds = {r["id"]: r for r in pred_rows}
    rng = random.Random(seed)
    pairs, right = [], []
    for g in gold_records:
        p = preds.get(g["id"])
        if p is None:
            continue
        parsed = p.get("parsed") or parse_judgement(p.get("raw", "")).to_dict()
        if is_wrong(g, parsed):
            rejected = p.get("raw", "").strip() or near_miss(g, rng)
            pairs.append(_row(g, data_dir, rejected, "model_error"))
        else:
            right.append(g)
    rng.shuffle(right)
    for g in right[: max(0, min_pairs - len(pairs))]:
        pairs.append(_row(g, data_dir, near_miss(g, rng), "near_miss"))
    return pairs


def _row(g: dict, data_dir: Path, rejected: str, source: str) -> dict:
    return {
        "id": g["id"],
        "images": [str(data_dir / g["image"])],
        "prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": _prompt_text(g)}]}],
        "chosen": [{"role": "assistant", "content": [{"type": "text", "text": g["target"]}]}],
        "rejected": [{"role": "assistant", "content": [{"type": "text", "text": rejected}]}],
        "source": source,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="synth dataset dir (e.g. generated with --difficulty hard)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--preds", required=True, help="the SFT model's predictions JSONL on that split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-pairs", type=int, default=0, help="top up with near-miss negatives to this many pairs")
    a = ap.parse_args(argv)
    gold = [json.loads(line) for line in open(Path(a.data) / f"{a.split}.jsonl")]
    preds = [json.loads(line) for line in open(a.preds)]
    pairs = build_pairs(gold, preds, a.data, a.min_pairs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    n_err = sum(p["source"] == "model_error" for p in pairs)
    print(json.dumps({"pairs": len(pairs), "model_error": n_err, "near_miss": len(pairs) - n_err, "out": a.out}))


if __name__ == "__main__":
    main()
