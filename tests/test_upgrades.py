"""Tests for the Dec 2026 upgrades: localisation (bbox + IoU), shoes, counterfactual twins, the training-free
ICL judge, the 16-bit LoRA training config, hard-negative DPO pairs, the AnchorBench gate and repo hygiene.
CPU only, no model downloads, no network beyond a local fake OpenAI-compatible server."""
import http.server
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from core.schema import (BBOX_SCALE, DEFECTS, JUDGE_PROMPT, JUDGE_PROMPT_CLS, bbox_iou, build_target,
                         normalise_bbox, parse_judgement)
from synth.generate import CLEAN_OVERRIDE, GenConfig, Thresholds, derive_labels, generate_dataset, generate_one

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- schema / bbox
def test_bbox_target_roundtrip_and_pass_has_null_box():
    t = build_target(["floating_offset"], "floating", [100, 200, 300, 400])
    assert list(json.loads(t)) == ["verdict", "defects", "bbox", "reason"]
    p = parse_judgement(t)
    assert p.strict_valid and p.bbox == [100, 200, 300, 400]
    t_pass = build_target([], "fine", [1, 2, 3, 4])
    assert json.loads(t_pass)["bbox"] is None and parse_judgement(t_pass).strict_valid
    assert "bbox" not in json.loads(build_target(["wrong_scale"], "r"))  # classic 3-key target unchanged
    assert parse_judgement(build_target(["wrong_scale"], "r")).strict_valid


@pytest.mark.parametrize("box,expected,strict", [
    ([10, 20, 30, 40], [10, 20, 30, 40], True),
    ([0.1, 0.2, 0.3, 0.4], [100, 200, 300, 400], False),          # fractions -> 0..1000 grid
    ([30, 40, 10, 20], [10, 20, 30, 40], False),                    # swapped corners repaired
    ({"x0": 1, "y0": 2, "x1": 3, "y1": 4}, [1, 2, 3, 4], False),
    ("[5, 6, 7, 8]", [5, 6, 7, 8], False),
    ([[5, 6, 7, 8]], [5, 6, 7, 8], False),
    ([1, 2, 3], None, False),
    ([5, 5, 5, 9], None, False),                                    # zero width
])
def test_bbox_parsing_is_lenient_but_flags_repairs(box, expected, strict):
    p = parse_judgement(json.dumps({"verdict": "fail", "defects": ["floating_offset"], "bbox": box, "reason": "r"}))
    assert p.valid and p.verdict == "fail"
    assert (p.bbox == pytest.approx(expected)) if expected else p.bbox is None
    assert p.strict_valid == strict


def test_bbox_on_pass_is_dropped_and_qwen_style_key_accepted():
    p = parse_judgement('{"verdict": "pass", "defects": [], "bbox": [1, 2, 3, 4], "reason": "ok"}')
    assert p.valid and p.bbox is None and not p.strict_valid
    q = parse_judgement('{"verdict": "fail", "defects": ["wrong_scale"], "bbox_2d": [1, 2, 30, 40], "reason": "r"}')
    assert q.bbox == [1, 2, 30, 40] and not q.strict_valid


def test_iou_and_normalise():
    assert bbox_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert bbox_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)
    assert bbox_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert bbox_iou(None, [0, 0, 1, 1]) == 0.0
    assert normalise_bbox((0, 0, 200, 100), 400, 400) == [0, 0, 500, 250]
    assert normalise_bbox((-50, -50, 900, 900), 400, 400) == [0, 0, BBOX_SCALE, BBOX_SCALE]
    assert normalise_bbox((500, 500, 600, 600), 400, 400) is None  # entirely off-frame


def test_prompts():
    assert '"bbox"' in JUDGE_PROMPT and '"bbox"' not in JUDGE_PROMPT_CLS
    assert all(d in JUDGE_PROMPT for d in DEFECTS)


# ----------------------------------------------------------------------------- synth: boxes, shoes, twins
def test_records_carry_gold_boxes(tiny_dataset):
    out, _ = tiny_dataset
    recs = [json.loads(line) for s in ("train", "val", "test") for line in open(out / f"{s}.jsonl")]
    n_fail = 0
    for r in recs:
        assert r["prompt_version"] == "v2-bbox"
        assert r["messages"][0]["content"][1]["text"] == JUDGE_PROMPT
        parsed = parse_judgement(r["target"])
        assert parsed.strict_valid
        if r["verdict"] == "fail":
            n_fail += 1
            box = r["bbox"]
            assert box is not None and 0 <= box[0] < box[2] <= BBOX_SCALE and 0 <= box[1] < box[3] <= BBOX_SCALE
            assert parsed.bbox == box
        else:
            assert r["bbox"] is None and json.loads(r["target"])["bbox"] is None
        assert r["params"]["accessory_bbox"] is not None
    assert n_fail > 0


def test_no_bbox_config_gives_classic_targets(tmp_path):
    generate_dataset(tmp_path, GenConfig(n=6, seed=2, size=96, localise=False), log_every=0)
    recs = [json.loads(line) for s in ("train", "val", "test") for line in open(tmp_path / f"{s}.jsonl")]
    assert all("bbox" not in json.loads(r["target"]) and r["prompt_version"] == "v1" for r in recs)
    assert all(r["messages"][0]["content"][1]["text"] == JUDGE_PROMPT_CLS for r in recs)


def test_box_covers_the_drawn_accessory():
    """The box must sit on the accessory: for a pure offset defect it moves with the offset."""
    cfg = GenConfig(seed=11, size=128)
    _, p = generate_one(0, cfg, override={"offset_norm": 0.0})
    _, p_moved = generate_one(0, cfg, override={"offset_norm": 1.2, "offset_angle_rad": 0.0})
    a, b = p["accessory_bbox"], p_moved["accessory_bbox"]
    assert b[0] > a[0] and b[2] >= a[2]  # moved right (+x)


def test_shoe_frames():
    cfg = GenConfig(seed=4, size=96, ring_fraction=0.0, shoe_fraction=1.0, p_offset=0.4, p_scale=0.4,
                    p_rotation=0.4, p_occlusion=0.4)
    seen = set()
    for i in range(24):
        img, p = generate_one(i, cfg)
        assert p["kind"] == "shoe" and img.size == (96, 96)
        assert p["rotation_applicable"] and p["occlusion_applicable"]
        assert p["accessory_bbox"] is not None
        seen.update(derive_labels(p, Thresholds()))
    assert seen == set(DEFECTS)
    a, pa = generate_one(3, cfg)
    b, pb = generate_one(3, cfg)
    assert np.array_equal(np.asarray(a), np.asarray(b)) and pa == pb


def test_shoe_fraction_zero_keeps_original_stream():
    """Adding shoes must not change existing ring/earring datasets (seed + index -> same frame)."""
    base = GenConfig(seed=7, size=96)
    with_field = GenConfig(seed=7, size=96, shoe_fraction=0.0, localise=False)
    for i in range(4):
        a, pa = generate_one(i, base)
        b, pb = generate_one(i, with_field)
        assert np.array_equal(np.asarray(a), np.asarray(b)) and pa == pb


def test_clean_counterfactual_twin():
    cfg = GenConfig(seed=5, size=96, p_offset=0.9)
    idx = next(i for i in range(50) if derive_labels(generate_one(i, cfg)[1], cfg.thresholds))
    img, p = generate_one(idx, cfg)
    twin, pt = generate_one(idx, cfg, override=CLEAN_OVERRIDE)
    assert derive_labels(pt, cfg.thresholds) == []
    assert pt["kind"] == p["kind"] and pt["style"] == p["style"] and pt["scene"] == p["scene"]
    assert pt["photometric"] == p["photometric"]
    assert not np.array_equal(np.asarray(img), np.asarray(twin))


@pytest.fixture(scope="module")
def icl_data(tmp_path_factory):
    from synth.counterfactuals import make_counterfactuals
    out = tmp_path_factory.mktemp("icl")
    generate_dataset(out, GenConfig(n=40, seed=21, size=96), log_every=0)
    make_counterfactuals(out, "train")
    return out


def test_counterfactual_bank_files(icl_data):
    cf = [json.loads(line) for line in open(icl_data / "counterfactuals" / "train.jsonl")]
    train = {json.loads(line)["id"]: json.loads(line) for line in open(icl_data / "train.jsonl")}
    assert cf and all(r["verdict"] == "pass" and r["bbox"] is None for r in cf)
    assert len(cf) == sum(r["verdict"] == "fail" for r in train.values())
    for r in cf:
        assert r["counterfactual_of"] in train and (icl_data / r["image"]).exists()
        assert r["params"]["style"] == train[r["counterfactual_of"]]["params"]["style"]


# ----------------------------------------------------------------------------- ICL judge
def test_pixel_embedder_and_retrieval(icl_data):
    from eval.icl import DemoBank, PixelEmbedder
    emb = PixelEmbedder()
    bank = DemoBank.from_dataset(icl_data, "train", emb)
    assert bank.emb.shape[0] == len(bank.records) and np.allclose(np.linalg.norm(bank.emb, axis=1), 1, atol=1e-4)
    assert list(icl_data.glob("emb_pixel_train_*.npy"))  # cached
    fail_i = next(i for i, r in enumerate(bank.records) if r["verdict"] == "fail")
    q = bank.emb[fail_i]
    # self-retrieval is excluded; the excluded frame's twin is excluded too
    excl = bank.exclusions_for(bank.records[fail_i]["_abs_image"])
    assert fail_i in excl and bank.twin[fail_i] in excl
    demos = bank.retrieve(q, k=6, exclude=excl, counterfactual=True)
    idx = [i for i, _ in demos]
    assert len(idx) == 6 and fail_i not in idx and len(set(idx)) == 6
    for a, b in zip(idx[::2], idx[1::2]):  # opposite-label pairs
        assert bank.verdict[a] != bank.verdict[b]
    sims = [max(demos[n][1], demos[n + 1][1]) for n in range(0, 6, 2)]
    assert sims == sorted(sims)  # most similar pair last, next to the query
    plain = bank.retrieve(q, k=4, exclude=excl, counterfactual=False)
    assert [s for _, s in plain] == sorted(s for _, s in plain)  # least similar first, too


class _FakeVLM(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeVLM.seen.append(body)
        reply = build_target(["floating_offset"], "off the finger", [100, 100, 300, 300])
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture()
def fake_vlm():
    _FakeVLM.seen = []
    srv = http.server.HTTPServer(("127.0.0.1", 0), _FakeVLM)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_icl_judge_builds_few_shot_chat(icl_data, fake_vlm):
    from eval.icl import DemoBank, ICLJudge, PixelEmbedder
    bank = DemoBank.from_dataset(icl_data, "train", PixelEmbedder())
    judge = ICLJudge(fake_vlm, bank, k=4)
    query = next(r for r in bank.records if r["verdict"] == "fail" and "counterfactual_of" not in r)
    res = judge.judge(query["_abs_image"])
    assert res.parsed.strict_valid and res.parsed.bbox == [100, 100, 300, 300]
    msgs = _FakeVLM.seen[-1]["messages"]
    assert len(msgs) == 2 * 4 + 1
    assert [m["role"] for m in msgs] == ["user", "assistant"] * 4 + ["user"]
    assert JUDGE_PROMPT in msgs[0]["content"][0]["text"]
    demo_ids = [d["id"] for d in res.extra["demos"]]
    assert query["id"] not in demo_ids and query["id"] + "-cf" not in demo_ids
    for m in msgs[1:-1:2]:
        assert parse_judgement(m["content"]).strict_valid  # demo answers are gold targets
    assert msgs[-1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert res.latency_s > 0


def test_run_judge_icl_cli_and_localisation_report(icl_data, fake_vlm, tmp_path):
    from baseline.data import load_split, read_jsonl
    from eval.evaluate import evaluate
    from eval.run_judge import main
    out = tmp_path / "icl.jsonl"
    main(["--backend", "icl", "--base-url", fake_vlm, "--icl-bank", str(icl_data), "--icl-k", "2",
          "--data", str(icl_data), "--split", "test", "--out", str(out), "--warmup", "0"])
    rows = read_jsonl(out)
    gold = load_split(str(icl_data), "test")
    assert len(rows) == len(gold) and all(len(r["extra"]["demos"]) == 2 for r in rows)
    blob = evaluate(gold, {"ICL": {r["id"]: r for r in rows}}, {}, tmp_path / "rep", placeholders=["VLM ft"])
    loc = blob["results"]["ICL"]["localisation"]
    if any(g["verdict"] == "fail" for g in gold):
        assert loc["bbox_rate"] == 1.0 and 0 <= loc["mean_iou"] <= 1
        assert "## Localisation" in (tmp_path / "rep" / "report.md").read_text()


def test_localisation_metrics():
    from eval.metrics import judge_metrics
    gold = [{"id": "a", "verdict": "fail", "defects": ["wrong_scale"], "bbox": [0, 0, 100, 100]},
            {"id": "b", "verdict": "fail", "defects": ["wrong_scale"], "bbox": [0, 0, 100, 100]},
            {"id": "c", "verdict": "fail", "defects": ["wrong_scale"], "bbox": [0, 0, 100, 100]},
            {"id": "d", "verdict": "pass", "defects": [], "bbox": None}]

    def row(i, raw):
        return {"id": i, "raw": raw, "latency_s": 0.1, "parsed": parse_judgement(raw).to_dict()}
    preds = {"a": row("a", build_target(["wrong_scale"], "r", [0, 0, 100, 100])),      # IoU 1
             "b": row("b", build_target(["wrong_scale"], "r", [50, 0, 150, 100])),     # IoU 1/3
             "c": row("c", build_target(["wrong_scale"], "r")),                        # no box
             "d": row("d", build_target([], "ok", None))}
    loc = judge_metrics(gold, preds)["localisation"]
    assert loc["n"] == 3 and loc["bbox_rate"] == pytest.approx(2 / 3)
    assert loc["mean_iou"] == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert loc["mean_iou_when_given"] == pytest.approx((1 + 1 / 3) / 2)
    assert loc["acc_iou50"] == pytest.approx(1 / 3) and loc["detect_and_localise"] == pytest.approx(1 / 3)
    assert judge_metrics([{"id": "x", "verdict": "pass", "defects": []}],
                         {"x": row("x", build_target([], "ok"))})["localisation"] is None


# ----------------------------------------------------------------------------- training config (no GPU)
def test_training_defaults_to_16bit_lora():
    from train.finetune_qlora_unsloth import (ABLATIONS, FALLBACK_MODEL, ablation_args, build_parser, load_kwargs,
                                              method_label, record_prompt)
    a = build_parser().parse_args([])
    assert a.quant == "16bit" and a.lora_r == 16 and not a.no_vision_lora
    assert load_kwargs("16bit")["load_in_4bit"] is False and load_kwargs("4bit")["load_in_4bit"] is True
    assert method_label("16bit") == "LoRA (16-bit)" and "ablation" in method_label("4bit")
    with pytest.raises(ValueError):
        load_kwargs("8bit")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--quant", "8bit"])
    assert FALLBACK_MODEL == "unsloth/Qwen3-VL-2B-Instruct"
    ranks = {ab["lora_r"] for ab in ABLATIONS if ab["vision"] and ab["quant"] == "16bit"}
    assert ranks == {4, 16, 64}
    assert any(not ab["vision"] for ab in ABLATIONS) and any(ab["quant"] == "4bit" for ab in ABLATIONS)
    for ab in ABLATIONS:
        args = build_parser().parse_args(ablation_args(ab, "data/synth", "outputs/abl"))
        assert args.lora_r == ab["lora_r"] and args.quant == ab["quant"] and args.no_vision_lora == (not ab["vision"])
        assert args.eval_preds.endswith(f"abl_{ab['name']}.jsonl") and args.max_steps == 200
    assert record_prompt({"messages": [{"content": [{"type": "image"}, {"type": "text", "text": "P"}]}]}) == "P"
    assert record_prompt({}) == JUDGE_PROMPT


def test_notebook_wording_and_sections():
    nb = json.loads((ROOT / "train" / "finetune_qlora_unsloth.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"]]
    src = "\n".join(cells)
    assert cells[0].startswith("# TryOn-Judge: LoRA fine-tune") and "4-bit QLoRA is kept only as an ablation" in cells[0]
    assert 'QUANT      = "16bit"' in src and "load_kwargs(QUANT)" in src
    assert "load_in_4bit=True" not in src
    zero_shot = next(c for c in cells if "preds/zeroshot.jsonl" in c and "run_judge" in c)
    assert "--load-in-4bit" not in zero_shot
    for needle in ("FALLBACK_MODEL", "transformers v5", "fast_inference=False", "DPOTrainer", "ABLATIONS",
                   "--backend icl", "peak_vram_gb"):
        assert needle in src, needle
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            assert not c.get("outputs")


# ----------------------------------------------------------------------------- DPO pairs
def test_dpo_pairs(tiny_dataset):
    from train.dpo_pairs import build_pairs, is_wrong, near_miss
    import random
    data, _ = tiny_dataset
    gold = [json.loads(line) for line in open(data / "train.jsonl")][:10]
    preds = []
    for k, g in enumerate(gold):
        raw = g["target"] if k % 2 == 0 else build_target([] if g["defects"] else ["wrong_scale"], "wrong")
        preds.append({"id": g["id"], "raw": raw, "parsed": parse_judgement(raw).to_dict()})
    pairs = build_pairs(gold, preds, data, min_pairs=8, seed=0)
    errs = [p for p in pairs if p["source"] == "model_error"]
    assert len(errs) == 5 and len(pairs) == 8
    for p in pairs:
        chosen = p["chosen"][0]["content"][0]["text"]
        rejected = p["rejected"][0]["content"][0]["text"]
        assert chosen != rejected and parse_judgement(chosen).strict_valid and parse_judgement(rejected).valid
        assert Path(p["images"][0]).exists() and p["prompt"][0]["content"][0] == {"type": "image"}
    rng = random.Random(1)
    for g in gold:
        nm = parse_judgement(near_miss(g, rng)).to_dict()
        assert is_wrong(g, nm)
    good = parse_judgement(gold[0]["target"]).to_dict()
    assert not is_wrong(gold[0], good)


# ----------------------------------------------------------------------------- AnchorBench gate
class _StubJudge:
    """Fails every frame of segment s05 (occlusion), passes the rest."""

    def judge(self, path):
        from eval.backends import JudgeOutput
        bad = Path(path).name.startswith("s05")
        raw = build_target(["missing_occlusion"] if bad else [], "stub")
        return JudgeOutput(raw, parse_judgement(raw), 0.001)


def _frames(tmp_path):
    from PIL import Image
    d = tmp_path / "frames"
    d.mkdir()
    for seg, n in (("s01", 4), ("s02", 3), ("s05", 3)):
        for i in range(n):
            Image.new("RGB", (32, 32), (i * 40, 80, 120)).save(d / f"{seg}_{i:05d}.png")
    (d / "notes.txt").write_text("ignored")
    return d


def test_anchorbench_score_frames(tmp_path):
    from integrations.anchorbench.score_frames import score_frames, to_markdown
    d = _frames(tmp_path)
    s = score_frames(_StubJudge(), d, "ring", tmp_path / "p.jsonl", max_fail_rate=0.5, max_segment_fail_rate=0.5,
                     backend_name="stub")
    assert s["frames"] == 10 and s["fail"] == 3 and s["fail_rate"] == pytest.approx(0.3)
    assert set(s["segments"]) == {"s01", "s02", "s05"} and s["segments"]["s05"]["fail_rate"] == 1.0
    assert not s["passed"] and any("s05" in r for r in s["gate_reasons"])  # segment gate trips
    s2 = score_frames(_StubJudge(), d, "ring", tmp_path / "p2.jsonl", max_fail_rate=0.5, backend_name="stub")
    assert s2["passed"]
    md = to_markdown(s)
    assert "| s05 | 3 | 3 | 0 | 1.000 | missing_occlusion (3) |" in md and "failed" in md
    # segments from an AnchorBench labels@1 file override file-name prefixes
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"schema": "anchorbench/labels@1", "mode": "ring", "points": ["ring_anchor"],
                                  "frames": [{"file": "s05_00000.png", "width": 32, "height": 32,
                                              "segment": "occl", "points": {}}]}))
    s3 = score_frames(_StubJudge(), d, "ring", tmp_path / "p3.jsonl", labels=str(labels), max_fail_rate=1.0)
    assert s3["segments"]["occl"]["frames"] == 1 and s3["segments"]["s05"]["frames"] == 2


def test_anchorbench_cli_bag_mode_and_workflow_snippet(tmp_path):
    import yaml
    from integrations.anchorbench.score_frames import main
    assert main(["--frames", str(_frames(tmp_path)), "--mode", "bag"]) == 2
    wf = yaml.safe_load((ROOT / "integrations" / "anchorbench" / "tryon-judge-gate.yml").read_text())
    steps = wf["jobs"]["judge-frames"]["steps"]
    assert any("integrations.anchorbench.score_frames" in (s.get("run") or "") for s in steps)


# ----------------------------------------------------------------------------- repo hygiene
def test_repo_hygiene_files():
    import yaml
    readme = (ROOT / "README.md").read_text()
    assert "Resume bullets" not in readme and "<details>" in readme
    assert "PRIVATE_NOTES.md" in (ROOT / ".gitignore").read_text()
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert cff["cff-version"] and cff["title"] and cff["authors"]
    pc = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    hooks = {h["id"] for r in pc["repos"] for h in r["hooks"]}
    assert {"ruff", "ruff-format", "nbstripout"} <= hooks
    assert (ROOT / "docs" / "cpu_smoke.md").exists() and (ROOT / "docs" / "space_plan.md").exists()
