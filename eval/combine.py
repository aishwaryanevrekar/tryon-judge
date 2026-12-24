"""One verdict from the judge and the CNNs together. Everything is fitted on the validation split; the test sets are only read.

    python -m eval.combine --labels data/all --preds preds

A logistic regression over three numbers per image: the judge's log-odds of "fail", and for the 224 and 384 px CNNs how far the
strongest defect lies above its own threshold (in log-odds). Writes preds/combo_<split>.jsonl for every split that has all three,
and preds/combo.json with the weights and the 10-fold accuracy on validation (folds keep the frames of one photo together).
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np

from core.schema import DEFECTS, build_target, parse_judgement

PARTS = ("judge", "cnn_224", "cnn_384")


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def feature(name: str, row: dict, thresholds: list[float] | None) -> float:
    if name == "judge":
        q = row.get("p_fail")
        return float(logit(q)) if q is not None else {"fail": 2.0, "pass": -2.0}.get(row["parsed"]["verdict"], 0.0)
    return float((logit(row["extra"]["probs"]) - logit(thresholds)).max())


def fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 50) -> np.ndarray:
    """Newton's method; the last weight is the intercept and is not shrunk."""
    A = np.c_[X, np.ones(len(X))]
    R, w = l2 * np.diag([1.0] * X.shape[1] + [0.0]), np.zeros(A.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-A @ w))
        w = w - np.linalg.solve(A.T @ (A * (p * (1 - p))[:, None]) + R + 1e-9 * np.eye(len(w)), A.T @ (p - y) + R @ w)
    return w


def prob(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(X @ w[:-1] + w[-1])))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--runs", type=Path, default=Path("runs"), help="holds cnn_224/config.json and cnn_384/config.json")
    a = ap.parse_args(argv)
    th = {k: json.loads((a.runs / k / "config.json").read_text())["thresholds"] for k in PARTS[1:]}

    def load(split):
        gold = [json.loads(x) for x in open(a.labels / f"{split}.jsonl")]
        P = {k: {r["id"]: r for r in map(json.loads, open(a.preds / f"{k}_{split}.jsonl"))} for k in PARTS}
        return gold, P, np.array([[feature(k, P[k][r["id"]], th.get(k)) for k in PARTS] for r in gold])

    gold, _, X = load("val")
    y = np.array([r["verdict"] == "fail" for r in gold], float)
    fold = np.array([zlib.crc32(((r["params"].get("scene") or {}).get("photo") or r["id"]).encode()) % 10 for r in gold])
    cv = np.zeros(len(y))
    for f in range(10):
        if (fold == f).any():
            cv[fold == f] = prob(fit(X[fold != f], y[fold != f]), X[fold == f])
    w = fit(X, y)
    out = {"parts": PARTS, "weights": w.round(5).tolist(), "val_accuracy_10fold": float(((cv >= 0.5) == y).mean()), "n_val": len(y)}
    (a.preds / "combo.json").write_text(json.dumps(out, indent=1))
    print(out)
    for f in sorted(a.labels.glob("*.jsonl")):
        s = f.stem
        if s == "train" or not all((a.preds / f"{k}_{s}.jsonl").exists() for k in PARTS):
            continue
        gold, P, X = load(s)
        rows = []
        for r, q in zip(gold, prob(w, X)):
            j, bad = P["judge"][r["id"]]["parsed"], []
            if q >= 0.5:  # what is wrong: the judge's own answer, else the CNNs' strongest defect
                m = np.mean([logit(P[k][r["id"]]["extra"]["probs"]) - logit(th[k]) for k in PARTS[1:]], 0)
                bad = j["defects"] or [DEFECTS[int(m.argmax())]]
            raw = build_target(bad, j.get("reason") or "", j.get("bbox") if bad else None)
            rows.append({"id": r["id"], "raw": raw, "p_fail": float(q), "latency_s": None, "parsed": parse_judgement(raw).to_dict()})
        (a.preds / f"combo_{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return out


if __name__ == "__main__":
    main()
