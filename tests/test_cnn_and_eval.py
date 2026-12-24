"""CPU smoke tests: 1-epoch CNN training on 64 synthetic frames, inference backends, eval report, label CLI.
No model downloads (weights=None)."""
import http.server
import json
import threading

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from core.schema import DEFECTS, build_target  # noqa: E402


@pytest.fixture(scope="module")
def cnn_run(tiny_dataset, tmp_path_factory):
    from baseline.train_cnn import train
    data, _ = tiny_dataset
    out = tmp_path_factory.mktemp("cnn")
    cfg = train(str(data), str(out), arch="resnet18", epochs=1, batch_size=16, img_size=96,
                pretrained=False, num_workers=0, threads=2)
    return out, cfg


@pytest.mark.slow
def test_cnn_smoke_train(cnn_run):
    out, cfg = cnn_run
    assert (out / "best.pt").exists() and (out / "config.json").exists()
    assert cfg["n_train"] > 0 and len(cfg["thresholds"]) == len(DEFECTS)
    loss = cfg["history"][0]["train_loss"]
    assert loss == loss and loss < 50  # finite


@pytest.mark.slow
def test_mobilenet_builds_and_runs():
    from baseline.model import build_model
    m = build_model("mobilenet_v3_small", pretrained=False).eval()
    logits, aux = m(torch.zeros(2, 3, 96, 96))
    assert logits.shape == (2, len(DEFECTS)) and aux.shape == (2, 3)


@pytest.mark.slow
def test_cnn_judge_and_eval_report(cnn_run, tiny_dataset, tmp_path):
    from eval.backends import CNNJudge
    from eval.evaluate import evaluate
    from eval.run_judge import iter_items, run
    from baseline.data import load_split, read_jsonl

    data, _ = tiny_dataset
    out, _ = cnn_run
    judge = CNNJudge(out)
    preds_path = tmp_path / "cnn.jsonl"
    summary = run(judge, iter_items(str(data), "test", None, None), str(preds_path), warmup=1, log_every=0)
    rows = read_jsonl(preds_path)
    assert summary["n"] == len(rows) > 0
    assert all(r["parsed"]["strict_valid"] for r in rows)  # CNN emits schema-valid JSON by construction

    # human CSV covering a few test ids -> agreement section
    gold = load_split(str(data), "test")
    human = tmp_path / "human.csv"
    from eval.human_labels import append_row
    for g in gold[:3]:
        append_row(human, {"id": g["id"], "image": g["image"], "verdict": g["verdict"], "labeler": "t",
                           **{d: int(d in g["defects"]) for d in DEFECTS}})
    blob = evaluate(gold, {"CNN": {r["id"]: r for r in rows}}, {"CNN": "0.05"}, tmp_path / "rep",
                    human_csv=str(human), placeholders=["VLM zero-shot"])
    md = (tmp_path / "rep" / "report.md").read_text()
    assert "TBD — run notebook" in md and "| CNN |" in md
    assert (tmp_path / "rep" / "metrics.json").exists()
    assert blob["human"]["synthetic labels"]["kappa"] == pytest.approx(1.0) or len(gold[:3]) < 2
    assert 0.0 <= blob["results"]["CNN"]["verdict_accuracy"] <= 1.0


class _FakeOpenAI(http.server.BaseHTTPRequestHandler):
    reply = build_target(["missing_occlusion"], "back of band visible")
    seen = {}

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeOpenAI.seen = body
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": "```json\n" + self.reply + "\n```"}}],
                          "usage": {"prompt_tokens": 300, "completion_tokens": 30}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_openai_compatible_backend(tiny_dataset):
    from eval.backends import OpenAICompatJudge
    data, _ = tiny_dataset
    srv = http.server.HTTPServer(("127.0.0.1", 0), _FakeOpenAI)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        j = OpenAICompatJudge(f"http://127.0.0.1:{srv.server_port}/v1", model="m")
        img = next((data / "images").iterdir())
        res = j.judge(img)
    finally:
        srv.shutdown()
    assert res.parsed.valid and not res.parsed.strict_valid  # fenced output: recovered, not strict
    assert res.parsed.defects == ["missing_occlusion"]
    content = _FakeOpenAI.seen["messages"][0]["content"]
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "verdict" in content[1]["text"]


def test_label_cli(tmp_path, tiny_dataset):
    from eval.human_labels import read_human_labels
    from eval.label_cli import main, parse_answer
    assert parse_answer("p") == ("pass", [], "")
    assert parse_answer("rc # tilted") == ("fail", ["wrong_rotation", "missing_occlusion"], "tilted")
    with pytest.raises(ValueError):
        parse_answer("xyz")
    data, _ = tiny_dataset
    answers = iter(["p", "bad", "os", "?", "q"])
    out = tmp_path / "h.csv"
    n = main(["--data", str(data), "--split", "train", "--out", str(out), "--labeler", "t"],
             input_fn=lambda _: next(answers))
    assert n == 3
    rows = read_human_labels(out)  # skip row dropped
    assert [r["verdict"] for r in rows] == ["pass", "fail"]
    assert rows[1]["defects"] == ["floating_offset", "wrong_scale"]
    # resumable: labelled ids are skipped
    answers2 = iter(["q"])
    assert main(["--data", str(data), "--split", "train", "--out", str(out)], input_fn=lambda _: next(answers2)) == 0


@pytest.mark.slow
def test_score_run_gate(cnn_run, tiny_dataset, tmp_path):
    from eval.score_run import main
    data, _ = tiny_dataset
    out, _ = cnn_run
    rc_strict = main(["--images", str(data / "images"), "--cnn-run", str(out), "--max-fail-rate", "0.0",
                      "--out", str(tmp_path / "r.json")])
    s = json.loads((tmp_path / "r.json").read_text())
    assert s["frames"] == 64
    assert rc_strict == (0 if s["fail_rate"] == 0 else 1)
    assert main(["--images", str(data / "images"), "--cnn-run", str(out), "--max-fail-rate", "1.0",
                 "--out", str(tmp_path / "r2.json")]) == 0
