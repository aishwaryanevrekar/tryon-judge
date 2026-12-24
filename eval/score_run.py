"""CI gate for a try-on system: judge every frame of a run and fail the build if too many are defective.

    python -m eval.score_run --images renders/run_042/ --backend cnn --cnn-run runs/cnn_resnet18 \
        --max-fail-rate 0.05 --out reports/run_042.json

Exit code 0 = pass, 1 = fail rate above threshold (use it in GitHub Actions / any CI).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from eval.backends import BACKENDS, add_backend_args, build_judge, judge_kwargs
from eval.run_judge import iter_items, run


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    invalid = sum(not r["parsed"]["valid"] for r in rows)
    fails = [r for r in rows if r["parsed"]["verdict"] == "fail"]
    counts = Counter(d for r in fails for d in r["parsed"]["defects"])
    return {"frames": n, "fail": len(fails), "invalid": invalid,
            "fail_rate": (len(fails) + invalid) / n if n else 0.0,
            "defect_counts": dict(counts), "failing_frames": [r["id"] for r in fails][:50]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--backend", choices=BACKENDS, default="cnn")
    add_backend_args(ap)
    ap.add_argument("--max-fail-rate", type=float, default=0.05)
    ap.add_argument("--out", default="reports/score_run.json")
    a = ap.parse_args(argv)
    judge = build_judge(a.backend, **judge_kwargs(a))
    preds = str(Path(a.out).with_suffix(".preds.jsonl"))
    run(judge, iter_items(None, "", a.images, None), preds, warmup=0, log_every=0)
    rows = [json.loads(line) for line in open(preds)]
    s = summarise(rows)
    s["threshold"] = a.max_fail_rate
    s["passed"] = s["fail_rate"] <= a.max_fail_rate
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))
    return 0 if s["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
