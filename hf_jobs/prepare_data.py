#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["huggingface_hub>=0.34", "numpy", "pillow"]
# ///
"""CPU job: render every frame of the v2 data set from the private photo pool and store it back as one tar.

Private repo ``tryon-judge-data``: code/ (this project), pool.tar (photo crops with anchors), frames_<NAME>.tar (the output)."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

R, W = "aishwaryanevrekar/tryon-judge-data", Path("/tmp/tj")
NAME = os.environ.get("NAME", "full")
N = (280, 42, 42, 42, 400) if NAME.startswith("smoke") else (17500, 1050, 1750, 600, 6000)
t0 = time.time()
snapshot_download(R, repo_type="dataset", local_dir=str(W), allow_patterns=["code/**", "pool.tar", "exclude.txt"])
C = W / "code"
shutil.unpack_archive(W / "pool.tar", W / "pool", filter="data")
if (W / "exclude.txt").exists():   # photos taken out of the pool after it was packed, one file name a line
    shutil.copy(W / "exclude.txt", W / "pool" / "exclude.txt")
    print("left out", len((W / "exclude.txt").read_text().split()), "photo crops", flush=True)
cpu = os.cpu_count() or 4
print("cpus", cpu, flush=True)
env = {**os.environ, "PYTHONPATH": str(C)}
env.pop("HF_TOKEN", None)
for cmd in (["synth.real", "--pool", W / "pool", "--out", W / "frames/real", "--train", N[0], "--val", N[1], "--test-seen", N[2], "--test-unseen", N[3]],
            ["synth.generate", "--size", 384, "--out", W / "frames/synth", "--n", N[4], "--seed", 0]):
    subprocess.run([sys.executable, "-m", *map(str, cmd), "--workers", str(cpu)], cwd=C, env=env, check=True)
    print(cmd[0], round((time.time() - t0) / 60, 1), "min", flush=True)
subprocess.run(["tar", "cf", str(W / f"frames_{NAME}.tar"), "-C", str(W / "frames"), "."], check=True)
api = HfApi()
assert api.repo_info(R, repo_type="dataset").private
api.upload_file(path_or_fileobj=str(W / f"frames_{NAME}.tar"), path_in_repo=f"frames_{NAME}.tar", repo_id=R, repo_type="dataset")
print("done", round((time.time() - t0) / 60, 1), "min", (W / f"frames_{NAME}.tar").stat().st_size // 2**20, "MB")
