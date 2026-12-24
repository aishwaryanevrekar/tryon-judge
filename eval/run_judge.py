"""Run a judge over a dataset split and write a predictions JSONL (one row per image).

    # CNN baseline (CPU)
    python -m eval.run_judge --backend cnn --cnn-run runs/cnn --data data/synth --split test --out preds/cnn.jsonl
    # GGUF via llama.cpp server (CPU) or any OpenAI-compatible endpoint
    python -m eval.run_judge --backend openai --base-url http://localhost:8080/v1 --data data/synth --out preds/ft_gguf.jsonl
    # transformers (GPU): zero-shot base, or base + LoRA adapter
    python -m eval.run_judge --backend transformers --model unsloth/Qwen3.5-2B --data data/synth --out preds/zeroshot.jsonl
    python -m eval.run_judge --backend transformers --model unsloth/Qwen3.5-2B --adapter outputs/lora --out preds/ft.jsonl
    # training-free in-context judge (frozen VLM + retrieved labelled demos, ArtifactLens-style)
    python -m eval.run_judge --backend icl --base-url http://localhost:8080/v1 --icl-bank data/synth --embedder siglip \
        --data data/synth --split test --out preds/icl.jsonl

Also works on a plain folder of images (``--images DIR``) for CI-style scoring of a try-on run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from baseline.data import load_split, write_jsonl
from eval.backends import BACKENDS, add_backend_args, build_judge, judge_kwargs


def iter_items(data: str | None, split: str, images: str | None, limit: int | None):
    if images:
        files = sorted(p for p in Path(images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
        items = [(p.stem, str(p)) for p in files]
    else:
        items = [(r["id"], r["_abs_image"]) for r in load_split(data, split)]
    return items[:limit] if limit else items


def run(judge, items, out: str, warmup: int = 1, log_every: int = 25) -> dict:
    rows = []
    for _, path in items[:warmup]:  # exclude model warm-up from latency stats
        judge.judge(path)
    t0 = time.time()
    for i, (rid, path) in enumerate(items):
        try:
            res = judge.judge(path)
            rows.append(res.to_row(rid))
        except Exception as e:  # noqa: BLE001  (network errors etc. count as invalid outputs)
            rows.append({"id": rid, "raw": "", "latency_s": None, "error": repr(e),
                         "parsed": {"strict_valid": False, "valid": False, "verdict": None, "defects": [],
                                    "reason": "", "errors": [repr(e)]}})
        if log_every and (i + 1) % log_every == 0:
            print(f"[run_judge] {i + 1}/{len(items)}", file=sys.stderr)
    write_jsonl(out, rows)
    n_fail = sum(r["parsed"]["verdict"] == "fail" for r in rows)
    return {"n": len(rows), "fail": n_fail, "wall_s": round(time.time() - t0, 2), "out": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=BACKENDS, required=True)
    ap.add_argument("--data", help="synth dataset dir (with {split}.jsonl)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--images", help="alternatively: a folder of images (no labels)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    add_backend_args(ap)
    ap.add_argument("--warmup", type=int, default=1)
    a = ap.parse_args(argv)
    if not a.data and not a.images:
        ap.error("--data or --images required")
    judge = build_judge(a.backend, **judge_kwargs(a))
    print(json.dumps(run(judge, iter_items(a.data, a.split, a.images, a.limit), a.out, warmup=a.warmup)))


if __name__ == "__main__":
    main()
