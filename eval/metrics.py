"""Metrics in plain numpy (no sklearn dependency).

Conventions
-----------
* A prediction whose output could not be parsed (``valid=False``) gets verdict ``None`` — it counts
  as *wrong* for verdict accuracy and kappa, and as "no defects predicted" for per-defect metrics.
* ``exact_match``: verdict and full defect set both correct.
* Localisation (only over gold *fail* frames that carry a gold ``bbox``): a missing or unparsable predicted
  box scores IoU 0. ``detect_and_localise`` follows SalArt-VQA's chained scoring: the frame counts only if
  the judge says "fail" *and* its box has IoU >= 0.5 with the gold box.
"""
from __future__ import annotations

import math

import numpy as np

from core.schema import DEFECTS, bbox_iou


def prf(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, bool)
    y_pred = np.asarray(y_pred, bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "support": int(y_true.sum()), "tp": tp, "fp": fp, "fn": fn}


def cohens_kappa(a, b) -> float:
    """Cohen's kappa for two raters over the same items (any hashable labels; None is its own label)."""
    a, b = list(a), list(b)
    assert len(a) == len(b), "raters must label the same items"
    n = len(a)
    if n == 0:
        return float("nan")
    cats = sorted({str(x) for x in a} | {str(x) for x in b})
    idx = {c: i for i, c in enumerate(cats)}
    m = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b):
        m[idx[str(x)], idx[str(y)]] += 1
    po = np.trace(m) / n
    pe = float((m.sum(0) * m.sum(1)).sum()) / (n * n)
    if math.isclose(pe, 1.0):
        return 1.0 if math.isclose(po, 1.0) else 0.0
    return float((po - pe) / (1 - pe))


def percentile(xs, q) -> float:
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, q)) if xs else float("nan")


def localisation_metrics(gold: list[dict], preds: dict[str, dict], iou_threshold: float = 0.5) -> dict | None:
    """IoU-based localisation scores over gold fail frames with a gold bbox. None if there are none."""
    rows = [g for g in gold if g.get("bbox") and g.get("verdict") == "fail" and g["id"] in preds]
    if not rows:
        return None
    ious, given, chained = [], [], []
    for g in rows:
        p = preds[g["id"]]["parsed"]
        box = p.get("bbox")
        iou = bbox_iou(g["bbox"], box) if box else 0.0
        ious.append(iou)
        given.append(box is not None)
        chained.append(p.get("verdict") == "fail" and iou >= iou_threshold)
    ious_a = np.asarray(ious)
    given_a = np.asarray(given)
    return {
        "n": len(rows),
        "bbox_rate": float(given_a.mean()),
        "mean_iou": float(ious_a.mean()),
        "mean_iou_when_given": float(ious_a[given_a].mean()) if given_a.any() else float("nan"),
        f"acc_iou{int(iou_threshold * 100)}": float((ious_a >= iou_threshold).mean()),
        "detect_and_localise": float(np.mean(chained)),
    }


def judge_metrics(gold: list[dict], preds: dict[str, dict]) -> dict:
    """gold: records with id/verdict/defects. preds: id -> prediction row (see run_judge)."""
    ids = [g["id"] for g in gold if g["id"] in preds]
    if not ids:
        raise ValueError("no overlapping ids between gold and predictions")
    G = {g["id"]: g for g in gold}
    gv = [G[i]["verdict"] for i in ids]
    pv = [preds[i]["parsed"]["verdict"] for i in ids]
    gd = np.array([[d in G[i]["defects"] for d in DEFECTS] for i in ids])
    pd_ = np.array([[d in (preds[i]["parsed"]["defects"] or []) for d in DEFECTS] for i in ids])

    per_defect = {d: prf(gd[:, j], pd_[:, j]) for j, d in enumerate(DEFECTS)}
    present = [d for d in DEFECTS if per_defect[d]["support"] > 0]
    macro_f1 = float(np.mean([per_defect[d]["f1"] for d in present])) if present else float("nan")
    fail_prf = prf([v == "fail" for v in gv], [v == "fail" for v in pv])
    exact = float(np.mean([(gv[k] == pv[k]) and bool((gd[k] == pd_[k]).all()) for k in range(len(ids))]))
    lat = [preds[i].get("latency_s") for i in ids]
    return {
        "n": len(ids),
        "verdict_accuracy": float(np.mean([a == b for a, b in zip(gv, pv)])),
        "verdict_kappa": cohens_kappa(gv, pv),
        "fail_detection": fail_prf,
        "exact_match": exact,
        "macro_f1": macro_f1,
        "per_defect": per_defect,
        "per_defect_kappa": {d: cohens_kappa(gd[:, j].astype(int), pd_[:, j].astype(int))
                             for j, d in enumerate(DEFECTS)},
        "json_valid_rate": float(np.mean([bool(preds[i]["parsed"].get("valid")) for i in ids])),
        "json_strict_rate": float(np.mean([bool(preds[i]["parsed"].get("strict_valid")) for i in ids])),
        "latency_mean_s": float(np.mean([x for x in lat if x is not None])) if any(x is not None for x in lat) else float("nan"),
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
        "localisation": localisation_metrics([G[i] for i in ids], preds),
    }


def cost_per_1000(latency_mean_s: float, usd_per_hour: float, concurrency: int = 1) -> dict:
    """Wall-clock and $ for 1000 sequential judgements at a given hardware price."""
    if latency_mean_s is None or math.isnan(latency_mean_s):
        return {"seconds": float("nan"), "usd": float("nan")}
    secs = latency_mean_s * 1000 / max(1, concurrency)
    return {"seconds": secs, "usd": secs / 3600 * usd_per_hour}
