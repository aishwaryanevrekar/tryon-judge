#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["huggingface_hub>=0.34"]
# ///
"""TryOn-Judge v2 on HF Jobs: short trial -> train -> validation gate -> one scoring of the held-out test sets.

Training data: frames on real photos (rendered by hf_jobs/prepare_data.py from the private photo pool, see synth/pools.py and synth/real.py) plus the
drawn frames of v1's generator (seed 0, first 6000 frames; v1 itself used the first 3000 with the same splits).

Test sets, all scored once and only if the judge beats every CNN on validation:
    test_seen    real photos, people never seen in training, same photo sources as training
    test_unseen  real photos from sources that training never sees for that product
    v1 test      the 280 drawn frames v1 was scored on (v1: judge 86.8 %, CNN 91.4 %)

CNNs: v1's recipe on v1's data (the 91.4 % model), and the same data as the judge at 224 px and at 384 px.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

U, T0 = "aishwaryanevrekar", time.time()
LIMIT_MIN = float(os.environ.get("LIMIT_MIN", "110"))
RUN = os.environ.get("RUN_ID", time.strftime("v2-%Y%m%d-%H%M%S", time.gmtime()))
SMOKE = os.environ.get("SMOKE") == "1"
FRAMES = os.environ.get("FRAMES", "smoke" if SMOKE else "full")  # which frames_<NAME>.tar of prepare_data.py to train on
BS = int(os.environ.get("BS", "8"))
CPUS = min(os.cpu_count() or 4, int(float(os.environ.get("CPU_CORES") or 16)))  # cpu_count is the host's, not ours
PY, W, S = sys.executable, Path("/tmp/tj"), Path("/tmp/stage")
api = HfApi(token=os.environ["HF_TOKEN"])
S.mkdir(parents=True, exist_ok=True)
steps = []


def left() -> float:
    return LIMIT_MIN - (time.time() - T0) / 60


def push(msg: str) -> None:
    (S / "manifest.json").write_text(json.dumps({"run": RUN, "steps": steps, "elapsed_min": round((time.time() - T0) / 60, 1)}, indent=1))
    api.upload_folder(repo_id=f"{U}/tryon-judge-results", repo_type="dataset", folder_path=str(S), path_in_repo=f"runs/{RUN}", commit_message=msg)


def sh(name: str, *cmds: list, must: bool = True, cap: float = 20) -> bool:
    """Run the commands of one step side by side; stop the job if a required one fails or takes over ``cap`` minutes."""
    print(f"===== {name} ({left():.0f} min left)", flush=True)
    t = time.time()
    ps = [subprocess.Popen([str(c) for c in cmd], cwd=W, env={**os.environ, "PYTHONPATH": str(W), "OMP_NUM_THREADS": str(max(1, CPUS // len(cmds)))}) for cmd in cmds]
    try:
        rc = [p.wait(timeout=max(1, min(left(), cap) * 60 - (time.time() - t))) for p in ps]
    except subprocess.TimeoutExpired:
        for p in ps:
            p.kill()
        rc = ["timeout"]
    steps.append({"step": name, "rc": rc, "min": round((time.time() - t) / 60, 2)})
    print(steps[-1], flush=True)
    if any(rc) and must:
        push(f"{RUN}: {name} failed")
        sys.exit(f"{name} failed")
    return not any(rc)


def rows(p) -> list[dict]:
    return [json.loads(x) for x in open(W / p)]


def link(name: str, parts: dict) -> None:
    """data/<name> made of other sets' records, with image paths kept valid."""
    d = W / "data" / name
    d.mkdir(parents=True, exist_ok=True)
    for split, srcs in parts.items():
        out = [{**r, "image": f"../{src}/{r['image']}"} for src, sp, keep in srcs for r in rows(f"data/{src}/{sp}.jsonl") if keep(r)]
        (d / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
        print(name, split, len(out), flush=True)


tok = os.environ["HF_TOKEN"]
DATA = W / "data"
snapshot_download(f"{U}/tryon-judge-data", repo_type="dataset", local_dir="/tmp/dl", token=tok, allow_patterns=["code/**", f"frames_{FRAMES}.tar"])
shutil.copytree("/tmp/dl/code", W, dirs_exist_ok=True)
shutil.unpack_archive(f"/tmp/dl/frames_{FRAMES}.tar", DATA, filter="data")
uv = shutil.which("uv")
sh("install", [uv, "pip", "install", "-q", "--python", PY, "-r", "train/requirements-colab.txt", "torchvision", "scipy"])
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
cpu = max(2, CPUS - 1)
every, v1 = (lambda r: True), (lambda r: int(r["id"].split("-")[1]) < 3000)
link("v1", {s: [("synth", s, v1)] for s in ("train", "val", "test")})
link("all", {"train": [("real", "train", every), ("synth", "train", every)], "val": [("real", "val", every), ("synth", "val", every)],
             "test_seen": [("real", "test_seen", every)], "test_unseen": [("real", "test_unseen", every)], "test_v1": [("synth", "test", v1)]})
TESTS = ("test_seen", "test_unseen", "test_v1")
CNNS = ("cnn_v1", "cnn_224", "cnn_384")
MF = [PY, "-m", "train.measure_first"]
TR = [*MF, "train", "--data", "data/all", "--batch-size", BS]
sh("trial_train", [*TR, "--limit", 240, "--max-steps", 25, "--out", "outputs/trial"])
sh("trial_score", [*MF, "score", "--data", "data/all", "--split", "val", "--limit", 16, "--latency-n", 2, "--adapter", "outputs/trial/lora", "--out", "preds/trial.jsonl"])
CNN = [PY, "-m", "baseline.train_cnn", "--arch", "resnet18", "--pretrained", "--epochs", 1 if SMOKE else 10]
sh("cnns", [*CNN, "--num-workers", max(2, cpu // 5), "--data", "data/v1", "--out", "runs/cnn_v1"],
   [*CNN, "--num-workers", max(2, cpu * 2 // 5), "--data", "data/all", "--out", "runs/cnn_224"],
   [*CNN, "--num-workers", max(2, cpu * 2 // 5), "--data", "data/all", "--out", "runs/cnn_384", "--img-size", 384])


def cnn_score(split: str) -> None:
    sh(f"cnn_{split}", *[[PY, "-m", "baseline.score_cnn", "--cnn-run", f"runs/{c}", "--data", "data/all", "--split", split,
                          "--num-workers", max(1, CPUS // 4), "--out", f"preds/{c}_{split}.jsonl"] for c in CNNS], cap=6)


def judge_score(split: str) -> None:
    sh(f"judge_{split}", [*MF, "score", "--data", "data/all", "--split", split, "--adapter", "outputs/v2/lora", "--out", f"preds/judge_{split}.jsonl"])


def stage(msg: str) -> None:
    for sub, dst in (("preds", "preds"), ("runs", "runs"), ("outputs/v2/lora", "lora"), ("reports", "report")):
        if (W / sub).exists():
            shutil.copytree(W / sub, S / dst, dirs_exist_ok=True)
    for f in (W / "data/all").glob("*.jsonl"):
        if f.stem != "train":
            (S / "labels").mkdir(exist_ok=True)
            shutil.copy(f, S / "labels" / f.name)
    shutil.copy(W / "data/real/meta.json", S / "real_meta.json")
    if (W / "outputs/v2/train_stats.json").exists():
        shutil.copy(W / "outputs/v2/train_stats.json", S / "train_stats.json")
    push(f"{RUN}: {msg}")


stage("CNNs trained")
cnn_score("val")
stage("CNNs scored on validation")
s = json.loads((W / "outputs/trial/train_stats.json").read_text())
s, warm = s["s_per_step_steady"], s["warmup_s"]
full = 25 if SMOKE else int(2 * len(rows("data/all/train.jsonl")) / BS)
fit = int(((left() - 35) * 60 - 1.5 * warm) / (s * 1.15))  # 35 min kept for scoring and upload
n_steps = min(full, max(fit, 0))
print(f"{s:.2f} s/step in the trial; {full} steps wanted, {fit} fit; training {n_steps}", flush=True)
if n_steps < full * 0.4:
    stage("too slow")
    sys.exit("too slow for the time limit")
sh("train", [*TR, "--max-steps", n_steps, "--out", "outputs/v2"], cap=left() - 25)
stage("judge trained")
judge_score("val")
G = {r["id"]: r["verdict"] for r in rows("data/all/val.jsonl")}
val = {k: sum(r["parsed"]["verdict"] == G[r["id"]] for r in rows(f"preds/{k}_val.jsonl")) / len(G) for k in ("judge", *CNNS)}
print("VAL", val, flush=True)
(S / "val_accuracy.json").write_text(json.dumps(val, indent=1))
stage(f"validation {val}")
if val["judge"] <= max(val[c] for c in CNNS) and not SMOKE:
    sys.exit("the judge does not beat the CNNs on validation: test sets left untouched")
for t in TESTS:
    cnn_score(t)
    judge_score(t)
sh("report", [PY, "-m", "eval.report_v2", "--labels", "data/all", "--preds", "preds", "--out", "reports"], must=False)
stage("test scored")
