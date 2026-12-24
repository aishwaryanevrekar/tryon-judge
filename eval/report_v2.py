"""Scores with confidence ranges for every system on every test set.

    python -m eval.report_v2 --labels data/all --preds preds --out reports

"Positive" is a faulty image: precision = of the images called faulty, how many are; recall = of the faulty images, how many
were caught. Accuracy has a Wilson 95 % interval; the rest have bootstrap intervals that resample whole photos, because
frames made from the same photo are not independent. An answer that can not be read counts as wrong.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from core.schema import DEFECTS
from eval.metrics import judge_metrics

NAMES = {"judge": "TryOn-Judge v2", "combo": "Judge and CNNs combined", "cnn_v1": "CNN, v1 recipe and data", "cnn_224": "CNN, same data, 224 px", "cnn_384": "CNN, same data, 384 px"}
SETS = {"test_unseen": "Real photos, unseen sources", "test_seen": "Real photos, unseen people", "test_v1": "v1's 280 drawn frames"}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def mcnemar(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided p-value for two systems right / wrong on the same images."""
    x, y = int((a & ~b).sum()), int((~a & b).sum())
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def scores(g: np.ndarray, p: np.ndarray, ok: np.ndarray) -> dict:
    tp, fp, fn = int((g & p).sum()), int((~g & p).sum()), int((g & ~p).sum())
    pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"accuracy": float(ok.mean()), "precision": pr, "recall": rc, "f1": 2 * pr * rc / max(1e-9, pr + rc)}


def system(gold: list[dict], pred: dict, boot: int = 1000) -> dict:
    g = np.array([r["verdict"] == "fail" for r in gold])
    v = [pred[r["id"]]["parsed"]["verdict"] for r in gold]
    p, ok = np.array([x == "fail" for x in v]), np.array([x == r["verdict"] for x, r in zip(v, gold)])
    m = scores(g, p, ok)
    groups: dict = {}
    for i, r in enumerate(gold):
        groups.setdefault((r["params"].get("scene") or {}).get("photo", r["id"]), []).append(i)
    G, rng = [np.array(x) for x in groups.values()], np.random.default_rng(0)
    B = []
    for _ in range(boot):
        i = np.concatenate([G[j] for j in rng.integers(len(G), size=len(G))])
        B.append(scores(g[i], p[i], ok[i]))
    ci = {k: [float(np.percentile([b[k] for b in B], q)) for q in (2.5, 97.5)] for k in m}
    ci["accuracy_wilson"] = wilson(int(ok.sum()), len(ok))
    jm = judge_metrics(gold, pred)
    return {"n": len(gold), "photos": len(G), **m, "ci95": ci,
            "confusion": {"faulty_caught": int((g & p).sum()), "faulty_missed": int((g & ~p).sum()),
                          "good_passed": int((~g & ok).sum()), "good_rejected": int((~g & ~ok).sum())},
            "per_defect": {d: {k: jm["per_defect"][d][k] for k in ("precision", "recall", "f1", "support")} for d in DEFECTS},
            "macro_f1_defects": jm["macro_f1"], "exact_match": jm["exact_match"], "json_valid": jm["json_valid_rate"],
            "localisation": jm["localisation"], "latency_p50_s": jm["latency_p50_s"], "_ok": ok}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res: dict = {}
    pc = lambda x: f"{100 * x:.1f}"  # noqa: E731
    L = ["# TryOn-Judge v2: test results", "", *__doc__.strip().splitlines()[4:]]
    for t, title in SETS.items():
        gold = [json.loads(x) for x in open(a.labels / f"{t}.jsonl")]
        R = {}
        for k in NAMES:
            f = a.preds / f"{k}_{t}.jsonl"
            if f.exists():
                P = {r["id"]: r for r in map(json.loads, open(f))}
                R[k] = system(gold, P)
                for key, of in (("by_product", lambda r: r["accessory"]), ("by_source", lambda r: r.get("source", "drawn"))):
                    R[k][key] = {}
                    for v in sorted({of(r) for r in gold}):
                        s = system([r for r in gold if of(r) == v], P, 300)
                        s.pop("_ok")
                        R[k][key][v] = s
        L += ["", f"## {title}", "", f"{len(gold)} images, {sum(r['verdict'] == 'fail' for r in gold)} faulty.", "",
              "| System | Accuracy (95 % range) | Precision | Recall | F1 (95 % range) | Good images rejected | Faults missed | Defects macro-F1 | Box found (IoU ≥ 0.5) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, m in R.items():
            c, q, lo = m["confusion"], m["ci95"], m["localisation"]
            L.append(f"| {NAMES[k]} | {pc(m['accuracy'])} ({pc(q['accuracy_wilson'][0])}–{pc(q['accuracy_wilson'][1])}) | {pc(m['precision'])} | {pc(m['recall'])} | "
                     f"{pc(m['f1'])} ({pc(q['f1'][0])}–{pc(q['f1'][1])}) | {c['good_rejected']}/{c['good_rejected'] + c['good_passed']} | "
                     f"{c['faulty_missed']}/{c['faulty_missed'] + c['faulty_caught']} | {pc(m['macro_f1_defects'])} | {pc(lo['acc_iou50']) if lo and lo['bbox_rate'] else 'none'} |")
        prods = sorted({r["accessory"] for r in gold})
        L += ["", "Accuracy / precision / recall / F1 by product:", "", "| System | " + " | ".join(prods) + " |", "|---" * (len(prods) + 1) + "|"]
        L += [f"| {NAMES[k]} | " + " | ".join("{} / {} / {} / {} (n={})".format(*(pc(m["by_product"][x][y]) for y in ("accuracy", "precision", "recall", "f1")), m["by_product"][x]["n"]) for x in prods) + " |" for k, m in R.items()]
        L += ["", "Precision / recall / F1 by defect:", "", "| System | " + " | ".join(DEFECTS) + " |", "|---" * (len(DEFECTS) + 1) + "|"]
        L += [f"| {NAMES[k]} | " + " | ".join("{} / {} / {}".format(*(pc(m["per_defect"][d][y]) for y in ("precision", "recall", "f1"))) for d in DEFECTS) + " |" for k, m in R.items()]
        if "judge" in R:
            L.append("")
            for k in R:
                if k != "judge":
                    R["judge"].setdefault("mcnemar_p", {})[k] = p = mcnemar(R["judge"]["_ok"], R[k]["_ok"])
                    L.append(f"Judge against {NAMES[k]}: McNemar p = {p:.2g}.")
        for m in R.values():
            m.pop("_ok")
        res[t] = R
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(res, indent=1))
    (a.out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
