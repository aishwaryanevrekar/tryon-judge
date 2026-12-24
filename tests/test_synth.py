import hashlib
import json
import math

import numpy as np
import pytest

from core.schema import DEFECTS, parse_judgement
from synth.generate import (GenConfig, Thresholds, derive_labels, generate_dataset, generate_one, make_record,
                            severity, severity_bin)


def _md5(img):
    return hashlib.md5(np.asarray(img).tobytes()).hexdigest()


def test_generate_one_is_deterministic():
    cfg = GenConfig(n=4, seed=7, size=96)
    for idx in range(4):
        a, pa = generate_one(idx, cfg)
        b, pb = generate_one(idx, cfg)
        assert _md5(a) == _md5(b)
        assert pa == pb


def test_different_seed_or_index_changes_image():
    cfg = GenConfig(seed=7, size=96)
    assert _md5(generate_one(0, cfg)[0]) != _md5(generate_one(1, cfg)[0])
    assert _md5(generate_one(0, cfg)[0]) != _md5(generate_one(0, GenConfig(seed=8, size=96))[0])


def test_dataset_files_deterministic(tmp_path):
    cfg = GenConfig(n=12, seed=3, size=96)
    generate_dataset(tmp_path / "a", cfg, log_every=0)
    generate_dataset(tmp_path / "b", cfg, log_every=0)
    for split in ("train", "val", "test"):
        assert (tmp_path / "a" / f"{split}.jsonl").read_text() == (tmp_path / "b" / f"{split}.jsonl").read_text()
    for f in sorted((tmp_path / "a" / "images").iterdir()):
        assert f.read_bytes() == (tmp_path / "b" / "images" / f.name).read_bytes()


BASE = {"kind": "ring", "offset_norm": 0.05, "scale": 1.0, "rotation_deg": 2.0,
        "rotation_applicable": True, "occlusion_applicable": True, "occlusion_on": True}


@pytest.mark.parametrize("change,expected", [
    ({}, []),
    ({"offset_norm": 0.9}, ["floating_offset"]),
    ({"scale": 0.6}, ["wrong_scale"]),
    ({"scale": 1.6}, ["wrong_scale"]),
    ({"rotation_deg": -40.0}, ["wrong_rotation"]),
    ({"rotation_deg": 40.0, "rotation_applicable": False}, []),
    ({"occlusion_on": False}, ["missing_occlusion"]),
    ({"occlusion_on": False, "occlusion_applicable": False}, []),
    ({"offset_norm": 1.0, "scale": 1.5, "rotation_deg": 50, "occlusion_on": False}, list(DEFECTS)),
])
def test_derive_labels(change, expected):
    assert derive_labels({**BASE, **change}, Thresholds()) == expected


def test_severity_bins():
    th = Thresholds()
    assert severity({**BASE}, [], th) == 0 and severity_bin(0, []) == "none"
    p = {**BASE, "offset_norm": 1.6}
    s = severity(p, ["floating_offset"], th)
    assert s == 1.0 and severity_bin(s, ["floating_offset"]) == "major"


def test_records_consistent_with_params(tiny_dataset):
    out, meta = tiny_dataset
    cfg = GenConfig()
    recs = [json.loads(line) for s in ("train", "val", "test") for line in open(out / f"{s}.jsonl")]
    assert len(recs) == 64 == meta["stats"]["n"]
    kinds = {r["accessory"] for r in recs}
    assert kinds == {"ring", "earring"}
    for r in recs:
        assert (out / r["image"]).exists()
        assert r["defects"] == derive_labels(r["params"], cfg.thresholds)
        assert r["labels"] == {d: int(d in r["defects"]) for d in DEFECTS}
        assert r["verdict"] == ("fail" if r["defects"] else "pass")
        # the chat target is strict, schema-valid JSON that round-trips to the labels
        parsed = parse_judgement(r["target"])
        assert parsed.strict_valid and parsed.verdict == r["verdict"] and parsed.defects == r["defects"]
        assert r["messages"][0]["content"][0] == {"type": "image", "image": r["image"]}
        assert r["messages"][1]["content"][0]["text"] == r["target"]
        if r["accessory"] == "earring" and r["params"]["style"]["earring"] == "stud":
            assert "wrong_rotation" not in r["defects"]
    # sanity: both pass and fail frames, and every defect appears at least once in 64 frames
    assert 0 < sum(r["verdict"] == "pass" for r in recs) < 64
    assert all(meta["stats"]["defect_counts"][d] > 0 for d in DEFECTS)


def test_label_gap_respected():
    """Clean jitter and defect ranges must not straddle the thresholds (labels are unambiguous)."""
    for diff in ("normal", "hard"):
        cfg = GenConfig(difficulty=diff)
        R, th = cfg.ranges(), cfg.thresholds
        assert R["offset_clean"][1] < th.offset < R["offset_def"][0]
        assert R["scale_small"][1] < th.scale_low < R["scale_clean"][0]
        assert R["scale_clean"][1] < th.scale_high < R["scale_big"][0]
        assert R["rot_clean"][1] < th.rotation_deg < R["rot_def"][0]


def test_make_record_reason_mentions_defects():
    p = {**BASE, "offset_norm": 1.0, "scale": 1.0, "style": {}, "scene": {}}
    rec = make_record(0, "images/x.jpg", p, GenConfig(), "train")
    assert rec["defects"] == ["floating_offset"]
    assert "floating" in rec["target"] and math.isclose(rec["severity"], 0.625)


def test_photo_mode_with_sidecar(tmp_path):
    from PIL import Image
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (300, 400), (200, 160, 130)).save(photos / "hand.jpg")
    (photos / "keypoints.json").write_text(json.dumps(
        {"hand.jpg": {"kind": "ring", "anchor": [150, 220], "tip": [150, 100], "width": 40}}))
    meta = generate_dataset(tmp_path / "out", GenConfig(n=6, seed=1, size=96), photos_dir=str(photos), log_every=0)
    assert meta["stats"]["by_accessory"] == {"ring": 6}


def test_parallel_generation_identical(tmp_path):
    cfg = GenConfig(n=10, seed=5, size=96)
    generate_dataset(tmp_path / "serial", cfg, log_every=0, workers=1)
    generate_dataset(tmp_path / "par", cfg, log_every=0, workers=2)
    for split in ("train", "val", "test"):
        assert (tmp_path / "serial" / f"{split}.jsonl").read_text() == (tmp_path / "par" / f"{split}.jsonl").read_text()
    for f in sorted((tmp_path / "serial" / "images").iterdir()):
        assert f.read_bytes() == (tmp_path / "par" / "images" / f.name).read_bytes()
