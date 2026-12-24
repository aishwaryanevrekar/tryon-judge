import math

import pytest

from core.schema import build_target, parse_judgement
from eval.metrics import cohens_kappa, cost_per_1000, judge_metrics, prf


def test_prf_basic():
    m = prf([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
    assert m["tp"] == 2 and m["fp"] == 1 and m["fn"] == 1
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)


def test_prf_degenerate():
    m = prf([0, 0], [0, 0])
    assert m["precision"] == m["recall"] == m["f1"] == 0.0 and m["support"] == 0


def test_kappa_known_values():
    # Wikipedia example: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> po = 0.7, pe = 0.5, kappa = 0.4
    a = ["y"] * 20 + ["y"] * 5 + ["n"] * 10 + ["n"] * 15
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohens_kappa(a, b) == pytest.approx((0.7 - 0.5) / 0.5)
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert cohens_kappa([1, 1, 0, 0], [0, 0, 1, 1]) == pytest.approx(-1.0)
    assert cohens_kappa([1, 1, 1], [1, 1, 1]) == 1.0


def test_kappa_matches_sklearn_if_available():
    sk = pytest.importorskip("sklearn.metrics")
    import numpy as np
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, 200)
    b = np.where(rng.random(200) < 0.7, a, rng.integers(0, 3, 200))
    assert cohens_kappa(a, b) == pytest.approx(sk.cohen_kappa_score(a, b))


def _pred(rid, defects=None, raw=None, lat=0.01):
    raw = raw if raw is not None else build_target(defects, "r")
    return {"id": rid, "raw": raw, "latency_s": lat, "parsed": parse_judgement(raw).to_dict()}


def test_judge_metrics_end_to_end():
    gold = [
        {"id": "a", "verdict": "pass", "defects": []},
        {"id": "b", "verdict": "fail", "defects": ["floating_offset"]},
        {"id": "c", "verdict": "fail", "defects": ["wrong_scale", "missing_occlusion"]},
        {"id": "d", "verdict": "fail", "defects": ["wrong_rotation"]},
    ]
    preds = {
        "a": _pred("a", []),
        "b": _pred("b", ["floating_offset"]),
        "c": _pred("c", ["wrong_scale"]),
        "d": _pred("d", raw="I think it is fine?", lat=0.03),  # unparsable -> wrong
    }
    m = judge_metrics(gold, preds)
    assert m["n"] == 4
    assert m["verdict_accuracy"] == pytest.approx(0.75)
    assert m["exact_match"] == pytest.approx(0.5)
    assert m["json_valid_rate"] == pytest.approx(0.75)
    assert m["json_strict_rate"] == pytest.approx(0.75)
    assert m["per_defect"]["floating_offset"]["f1"] == 1.0
    assert m["per_defect"]["missing_occlusion"]["recall"] == 0.0
    assert m["per_defect"]["wrong_rotation"]["f1"] == 0.0
    assert m["macro_f1"] == pytest.approx((1 + 1 + 0 + 0) / 4)
    assert m["latency_mean_s"] == pytest.approx(0.015)


def test_cost():
    c = cost_per_1000(0.36, usd_per_hour=0.35)
    assert c["seconds"] == pytest.approx(360) and c["usd"] == pytest.approx(0.035)
    assert math.isnan(cost_per_1000(float("nan"), 1)["usd"])
