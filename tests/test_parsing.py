import pytest

from core.schema import build_target, canonical_defect, parse_judgement


def test_strict_roundtrip():
    t = build_target(["wrong_scale", "floating_offset"], "too big and floating")
    p = parse_judgement(t)
    assert p.strict_valid and p.valid
    assert p.verdict == "fail" and p.defects == ["floating_offset", "wrong_scale"]


def test_pass_target():
    p = parse_judgement(build_target([], "fine"))
    assert p.strict_valid and p.verdict == "pass" and p.defects == []


@pytest.mark.parametrize("text,verdict,defects", [
    ('```json\n{"verdict": "fail", "defects": ["missing_occlusion"], "reason": "x"}\n```', "fail", ["missing_occlusion"]),
    ('Sure! Here is my answer: {"verdict":"pass","defects":[],"reason":"ok"} Hope this helps.', "pass", []),
    ("{'verdict': 'fail', 'defects': ['rotation'], 'reason': 'tilted',}", "fail", ["wrong_rotation"]),
    ('{verdict: "FAIL", defects: ["Offset", "size"], reason: "r"}', "fail", ["floating_offset", "wrong_scale"]),
    ('{"verdict": "fail", "defects": "scale, occlusion", "reason": "r"}', "fail", ["wrong_scale", "missing_occlusion"]),
    ('{"verdict": "pass", "defects": ["wrong_scale"], "reason": "r"}', "fail", ["wrong_scale"]),
    ('{"verdict": "ok", "defects": [], "reason": "r"}', "pass", []),
    ('{"verdict": "fail", "defects": [], "reason": "something off"}', "fail", []),
    ('The render FAILS because of floating_offset.', "fail", ["floating_offset"]),
    ('{"verdict": "fail", "defects": ["floating_offset"], "reason": "brace } inside string"}', "fail", ["floating_offset"]),
])
def test_lenient_recovery(text, verdict, defects):
    p = parse_judgement(text)
    assert p.valid
    assert p.verdict == verdict and p.defects == defects


@pytest.mark.parametrize("text", ['{"verdict": "fail", "defects": ["floating_offset"], "reason": "r"}'])
def test_strict_only_for_clean_json(text):
    assert parse_judgement(text).strict_valid
    assert not parse_judgement("```json\n" + text + "\n```").strict_valid
    assert not parse_judgement(text.replace("floating_offset", "offset")).strict_valid


@pytest.mark.parametrize("text", ["", "I cannot see the image.", "{not json at all", None])
def test_invalid(text):
    p = parse_judgement(text)
    assert not p.valid and not p.strict_valid and p.verdict is None


def test_unknown_defect_dropped_but_flagged():
    p = parse_judgement('{"verdict": "fail", "defects": ["color_bleed", "scale"], "reason": "r"}')
    assert p.valid and not p.strict_valid and p.defects == ["wrong_scale"]
    assert any("unknown_defect" in e for e in p.errors)


def test_canonical_defect():
    assert canonical_defect("Missing Occlusion") == "missing_occlusion"
    assert canonical_defect("earring not on lobe") == "floating_offset"
    assert canonical_defect("banana") is None
