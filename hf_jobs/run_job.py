#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["huggingface_hub>=0.34"]
#
# [tool.hf-jobs]
# flavor = "l4x1"
# secrets = ["HF_TOKEN"]
# ///
"""TryOn-Judge on Hugging Face Jobs: the GPU part of train/finetune_qlora_unsloth.ipynb, non-interactively.

Synthetic data -> zero-shot base VLM -> LoRA SFT on a 16-bit base (Unsloth) + scoring of the test split ->
ImageNet ResNet18 baseline -> eval.evaluate report, all through the repo's own CLIs
(synth.generate, eval.run_judge, train/finetune_qlora_unsloth.py, baseline.train_cnn, eval.evaluate).
Outputs (report, predictions, LoRA adapter, train stats, logs) go to a private HF dataset repo.

Runs on an L4 (l4x1), not a T4: latency and cost columns describe the L4 and must be labelled so.

    hf jobs uv run --flavor l4x1 --timeout 3h --secrets HF_TOKEN hf_jobs/run_job.py
    python hf_jobs/run_job.py --dry-run          # print the plan only

See hf_jobs/README.md for cost, monitoring and how to fill the README from the outputs.
"""
# ---------------------------------------------------------------------------
# Generic job runner (the same in every project's hf_jobs/run_job.py).
# Standard library only at import time: --dry-run needs no GPU, no network and
# no huggingface_hub.
# ---------------------------------------------------------------------------
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

GITHUB_USER = "aishwaryanevrekar"

PY = sys.executable


@dataclass
class Step:
    name: str
    cmd: list | Callable | None  # argv (with {placeholders}) or a callable(ctx)
    desc: str = ""
    cwd: str = "{repo}"
    optional: bool = False            # a failure is recorded and the run goes on
    env: dict | None = None
    final: bool = False               # runs even inside the --reserve-min window (report/summary steps)


def pip_install(*args: str) -> list:
    """`uv pip install` into this interpreter when uv exists (hf jobs uv run), else pip."""
    uv = shutil.which("uv")
    if uv:
        return [uv, "pip", "install", "--python", PY, *args]
    return [PY, "-m", "pip", "install", "-q", *args]


def fill(s: str, ctx: dict) -> str:
    for k, v in ctx.items():
        if isinstance(v, (str, int, float, Path)):
            s = s.replace("{" + k + "}", str(v))
    return s


def argv_of(step: Step, ctx: dict) -> list:
    return [fill(str(a), ctx) for a in step.cmd]


def base_parser(name: str, flavor: str, timeout_h: float) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit (no GPU, no network)")
    ap.add_argument("--json", action="store_true", help="with --dry-run: print the plan as JSON")
    ap.add_argument("--repo-url", default=os.environ.get("REPO_URL", f"https://github.com/{GITHUB_USER}/{name}"))
    ap.add_argument("--ref", default="main", help="branch or tag to clone")
    ap.add_argument("--repo-dir", default=None, help="use this existing checkout instead of cloning")
    ap.add_argument("--workdir", default=os.environ.get("HFJ_WORKDIR", "/tmp/hfjob"))
    ap.add_argument("--out-repo", default=f"{GITHUB_USER}/{name}-results",
                    help="private HF dataset repo that receives the outputs (created if missing)")
    ap.add_argument("--run-id", default=None, help="folder name under runs/ in --out-repo (default: UTC time + flavor)")
    ap.add_argument("--flavor-label", default=flavor, help="hardware label written into the run manifest")
    ap.set_defaults(timeout_h=timeout_h)
    ap.add_argument("--budget-min", type=float, default=None,
                    help="stop starting/continuing steps after this many minutes, so outputs are uploaded "
                         "before the job timeout kills the container (default: timeout - 10 min)")
    ap.add_argument("--reserve-min", type=float, default=0,
                    help="minutes of the budget kept for the final report/summary steps")
    ap.add_argument("--no-upload", action="store_true", help="keep outputs in --workdir only")
    ap.add_argument("--allow-public", action="store_true", help="allow uploading to an existing PUBLIC repo")
    ap.add_argument("--skip-install", action="store_true", help="skip the install step (local runs)")
    return ap


def make_ctx(a, name: str) -> dict:
    if a.budget_min is None:
        a.budget_min = a.timeout_h * 60 - 10
    work = Path(a.workdir).resolve()
    repo = Path(a.repo_dir).resolve() if a.repo_dir else work / name
    run_id = a.run_id or (_dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + a.flavor_label)
    return {"name": name, "py": PY, "work": str(work), "repo": str(repo), "stage": str(work / "upload"),
            "run_id": run_id, "out_repo": a.out_repo, "repo_url": a.repo_url, "ref": a.ref}


# ---- repository -----------------------------------------------------------

def fetch_repo(ctx: dict, a) -> None:
    repo = Path(ctx["repo"])
    if a.repo_dir:
        print(f"using existing checkout {repo}")
        return
    if (repo / ".git").exists() or (repo / "README.md").exists():
        print(f"{repo} already present")
        return
    repo.parent.mkdir(parents=True, exist_ok=True)
    if a.repo_url.startswith("hf://"):  # private HF model repo holding the code (no GitHub needed)
        from huggingface_hub import snapshot_download
        snapshot_download(a.repo_url[5:], repo_type="model", local_dir=str(repo), token=os.environ.get("HF_TOKEN"))
        return
    if shutil.which("git"):
        subprocess.run(["git", "clone", "--depth", "1", "--branch", a.ref, a.repo_url, str(repo)], check=True)
        return
    # No git in the image: GitHub tarball (GITHUB_TOKEN secret for a private repo).
    m = re.match(r"https://github\.com/([^/]+)/([^/.]+)", a.repo_url)
    if not m:
        raise SystemExit("git is not installed and --repo-url is not a github.com URL")
    owner, rname = m.groups()
    tok = os.environ.get("GITHUB_TOKEN")
    url = (f"https://api.github.com/repos/{owner}/{rname}/tarball/{a.ref}" if tok
           else f"https://github.com/{owner}/{rname}/archive/{a.ref}.tar.gz")
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"} if tok else {})
    tgz = repo.parent / f"{rname}.tar.gz"
    with urllib.request.urlopen(req) as r, open(tgz, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp = repo.parent / f".{rname}_extract"
    with tarfile.open(tgz) as t:
        try:
            t.extractall(tmp, filter="data")
        except TypeError:  # Python < 3.11.4
            t.extractall(tmp)
    (only,) = [p for p in tmp.iterdir() if p.is_dir()]
    only.rename(repo)
    shutil.rmtree(tmp, ignore_errors=True)
    tgz.unlink()


def repo_commit(repo: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


# ---- running --------------------------------------------------------------

def run_cmd(argv: list, cwd: str, log: Path, timeout_s: float, env: dict | None = None) -> str:
    """Runs argv, streams output to stdout and to `log`. Returns 'ok', 'failed (rc=N)' or 'killed: budget'."""
    log.parent.mkdir(parents=True, exist_ok=True)
    full_env = dict(os.environ, PYTHONUNBUFFERED="1", **(env or {}))
    with open(log, "a", encoding="utf-8") as lf:
        lf.write(f"$ (cd {cwd} && {shlex.join(argv)})\n")
        p = subprocess.Popen(argv, cwd=cwd, env=full_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, errors="replace", start_new_session=True)
        killed = threading.Event()

        def _kill():
            killed.set()
            try:
                os.killpg(p.pid, 9)
            except Exception:  # noqa: BLE001
                p.kill()

        timer = threading.Timer(max(timeout_s, 1), _kill)
        timer.start()
        try:
            for line in p.stdout:
                sys.stdout.write(line)
                lf.write(line)
            p.wait()
        finally:
            timer.cancel()
    if killed.is_set():
        return "killed: budget"
    return "ok" if p.returncode == 0 else f"failed (rc={p.returncode})"


def remaining_s(ctx: dict) -> float:
    return max(60.0, ctx.get("_deadline", time.time() + 3600) - time.time())


def copy_globs(src_root: str | Path, patterns: list, dst: str | Path, max_mb: float = 200) -> list:
    """Copies files matching glob patterns (relative to src_root) into dst, keeping relative paths."""
    src_root, dst = Path(src_root), Path(dst)
    out = []
    for pat in patterns:
        for f in sorted(src_root.glob(pat)):
            if not f.is_file():
                continue
            if f.stat().st_size > max_mb * 1e6:
                print(f"skip (>{max_mb} MB): {f}")
                continue
            t = dst / f.relative_to(src_root)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
            out.append(str(t.relative_to(dst)))
    return out


def upload(ctx: dict, a, message: str) -> None:
    if a.no_upload:
        return
    from huggingface_hub import HfApi  # lazy: not needed for --dry-run

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    if not ctx.get("_repo_checked"):
        api.create_repo(a.out_repo, repo_type="dataset", private=True, exist_ok=True)
        if not api.repo_info(a.out_repo, repo_type="dataset").private and not a.allow_public:
            raise SystemExit(f"{a.out_repo} exists and is PUBLIC; refusing to upload (pass --allow-public to override)")
        ctx["_repo_checked"] = True
    api.upload_folder(repo_id=a.out_repo, repo_type="dataset", folder_path=ctx["stage"],
                      path_in_repo=f"runs/{ctx['run_id']}", commit_message=message)


def print_plan(a, ctx: dict, steps: list, secrets: dict, info: dict) -> None:
    plan = [{"step": s.name, "desc": s.desc, "optional": s.optional, "cwd": fill(s.cwd, ctx),
             "argv": None if callable(s.cmd) else argv_of(s, ctx)} for s in steps]
    status = {k: ("set" if os.environ.get(k) else ("MISSING" if req else "not set (optional)"))
              for k, req in secrets.items()}
    if a.json:
        print(json.dumps({"ctx": {k: v for k, v in ctx.items() if not k.startswith("_")}, "secrets": status,
                          "info": info, "steps": plan}, indent=1))
        return
    print(f"DRY RUN: {ctx['name']}  (nothing is cloned, downloaded, trained or uploaded)")
    print(f"  repo      {ctx['repo_url']} @ {ctx['ref']} -> {ctx['repo']}")
    print(f"  outputs   hf://datasets/{ctx['out_repo']}/runs/{ctx['run_id']}  (private dataset repo)")
    for k, v in info.items():
        print(f"  {k:<9} {v}")
    print(f"  budget    {a.budget_min:.0f} min of steps, then upload"
          + (f" (last {a.reserve_min:g} min kept for the final report steps)" if a.reserve_min else ""))
    print("  secrets   " + ", ".join(f"{k}: {v}" for k, v in status.items()))
    for i, (s, p) in enumerate(zip(steps, plan), 1):
        opt = " (optional)" if s.optional else ""
        print(f"\n[{i:02d}] {s.name}{opt}: {s.desc}")
        if p["argv"] is not None:
            print(f"     (cd {p['cwd']} && {shlex.join(p['argv'])})")


def execute(a, ctx: dict, steps: list, secrets: dict, collect: Callable, info: dict) -> int:
    if a.dry_run:
        print_plan(a, ctx, steps, secrets, info)
        return 0
    missing = [k for k, req in secrets.items() if req and not os.environ.get(k)]
    if missing:
        print(f"missing secrets: {missing} (pass them with --secrets)", file=sys.stderr)
        return 2
    t_start = time.time()
    deadline = t_start + a.budget_min * 60
    ctx["_deadline"] = deadline
    stage = Path(ctx["stage"])
    stage.mkdir(parents=True, exist_ok=True)
    manifest = {"project": ctx["name"], "run_id": ctx["run_id"], "repo_url": a.repo_url, "ref": a.ref,
                "hardware_label": a.flavor_label, "argv": sys.argv[1:], "info": info,
                "started_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "steps": []}

    def flush(msg: str) -> None:
        manifest["elapsed_min"] = round((time.time() - t_start) / 60, 1)
        try:
            collect(ctx, stage)
        except Exception as e:  # noqa: BLE001 - collecting must never lose the upload
            print(f"collect error: {e!r}")
        (stage / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
        try:
            upload(ctx, a, msg)
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            print(f"upload failed (will retry at the end): {e!r}")

    failed = False
    for s in steps:
        rec = {"step": s.name, "optional": s.optional}
        remaining = deadline - time.time() - (0 if s.final else a.reserve_min * 60)
        if s.name == "install" and a.skip_install:
            rec["status"] = "skipped: --skip-install"
            manifest["steps"].append(rec)
            continue
        if failed or remaining < 60:
            rec["status"] = "skipped: " + ("earlier step failed" if failed else "budget")
            manifest["steps"].append(rec)
            continue
        t0 = time.time()
        log = stage / "logs" / f"{len(manifest['steps']) + 1:02d}_{s.name}.log"
        print(f"\n===== [{s.name}] {s.desc} =====", flush=True)
        try:
            if callable(s.cmd):
                s.cmd(ctx)
                status = "ok"
            else:
                status = run_cmd(argv_of(s, ctx), fill(s.cwd, ctx), log, remaining, s.env)
        except Exception as e:  # noqa: BLE001
            status = f"failed ({e!r})"
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a") as lf:
                lf.write(status + "\n")
        if s.name == "clone":
            manifest["commit"] = repo_commit(ctx["repo"])
        rec.update(status=status, minutes=round((time.time() - t0) / 60, 2))
        manifest["steps"].append(rec)
        print(f"----- [{s.name}] {status} in {rec['minutes']} min", flush=True)
        if status != "ok" and not s.optional:
            failed = True
        if s.name != "clone":
            flush(f"{ctx['run_id']}: after {s.name} ({status})")
    manifest["finished_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    manifest["result"] = "failed" if failed else "ok"
    flush(f"{ctx['run_id']}: final ({manifest['result']})")
    print(json.dumps(manifest["steps"], indent=1))
    if not a.no_upload:
        print(f"outputs: https://huggingface.co/datasets/{a.out_repo}/tree/main/runs/{ctx['run_id']}")
    return 1 if failed else 0


def snapshot(repo_id: str, local_dir: str, repo_type: str = "dataset", allow_patterns=None) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id, repo_type=repo_type, local_dir=local_dir, allow_patterns=allow_patterns,
                      token=os.environ.get("HF_TOKEN"))


def notebook_runner_cmd(src: str, dst: str, cwd: str, overrides: dict, marker: str) -> list:
    """argv that re-invokes this script to execute a project notebook headlessly (see exec_notebook)."""
    return [PY, os.path.abspath(__file__), "--exec-notebook", src, dst, cwd, marker, json.dumps(overrides)]


def exec_notebook(argv: list) -> int:
    """Executes notebook `src` with nbclient after appending `overrides` (NAME -> Python literal) to the code
    cell containing `marker`. Saves the executed notebook to `dst` after every cell, so a timeout or an error
    keeps the outputs so far."""
    import nbformat
    from nbclient import NotebookClient

    src, dst, cwd, marker, ov = argv
    ov = json.loads(ov)
    nb = nbformat.read(src, as_version=4)
    cells = [c for c in nb.cells if c.cell_type == "code" and marker in c.source]
    if not cells:
        raise SystemExit(f"parameter cell with {marker!r} not found in {src}")
    cells[0].source += "\n# ---- overrides from hf_jobs/run_job.py ----\n" + "\n".join(f"{k} = {v}" for k, v in ov.items())
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": cwd}})
    code_cells = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"]

    def _done(cell=None, cell_index=None, **_):
        nbformat.write(nb, dst)
        for o in (cell or {}).get("outputs", []):  # echo text output so `hf jobs logs` shows progress
            if o.get("output_type") == "stream":
                print(o.get("text", ""), end="")
            elif o.get("output_type") == "error":
                print(f"{o.get('ename')}: {o.get('evalue')}")
        print(f"[notebook] cell {cell_index} done ({code_cells.index(cell_index) + 1}/{len(code_cells)} code cells)", flush=True)

    client.on_cell_executed = _done
    try:
        client.execute()
    finally:
        nbformat.write(nb, dst)
    return 0


def entry(main: Callable, argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "--exec-notebook":
        return exec_notebook(argv[1:])
    return main(argv)


# ---------------------------------------------------------------------------
# TryOn-Judge plan
# ---------------------------------------------------------------------------
NAME = "tryon-judge"
FLAVOR, TIMEOUT_H = "l4x1", 3.0
FALLBACK_MODEL = "unsloth/Qwen3-VL-2B-Instruct"   # same as the notebook / training script
M = [PY, "-m"]


def build(a) -> tuple:
    ctx = make_ctx(a, NAME)
    ctx["model_id"] = a.model_id
    out = "outputs/tryon-judge"
    ft = [PY, "train/finetune_qlora_unsloth.py", "--data", "data/synth", "--model-id", "{model_id}", "--quant", "16bit",
          "--image-size", str(a.image_size), "--max-steps", str(a.max_steps), "--lora-r", str(a.lora_r), "--out", out,
          "--eval-preds", "preds/finetuned.jsonl", "--eval-split", "test", "--eval-limit", str(a.eval_limit)]
    if a.gguf:
        ft += ["--gguf", a.gguf]
    s = [
        Step("clone", lambda c: fetch_repo(c, a), "clone the repo (git, or GitHub tarball if git is missing)", cwd="{work}"),
        Step("gpu", ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], "record the GPU", optional=True),
        Step("install", pip_install("-r", "train/requirements-colab.txt", "torchvision"),
             "pip install train/requirements-colab.txt (unsloth, trl, ...) + torchvision"),
        Step("resolve_model", resolve_model, f"use {a.model_id}; fall back to {FALLBACK_MODEL} if transformers < 5 (as the notebook does)"),
        Step("synth", M + ["synth.generate", "--out", "data/synth", "--n", str(a.n_images), "--seed", "0", "--size",
                           str(a.image_size), "--shoe-fraction", str(a.shoe_frac), "--workers", "2"],
             f"{a.n_images} synthetic frames with defect boxes (CPU)"),
        Step("counterfactuals", M + ["synth.counterfactuals", "--data", "data/synth", "--split", "train"],
             "clean twins (only the ICL baseline uses them)", optional=True),
        Step("zeroshot", M + ["eval.run_judge", "--backend", "transformers", "--model", "{model_id}", "--data", "data/synth",
                              "--split", "test", "--limit", str(a.eval_limit), "--out", "preds/zeroshot.jsonl"],
             "zero-shot base model on the test split", optional=True),
        Step("finetune", ft, f"LoRA SFT, 16-bit base, r={a.lora_r}, {a.max_steps} steps, then score test -> preds/finetuned.jsonl"),
        Step("cnn_train", M + ["baseline.train_cnn", "--data", "data/synth", "--out", "runs/cnn_resnet18_imagenet",
                               "--arch", "resnet18", "--pretrained", "--epochs", "10"], "ImageNet ResNet18 baseline", optional=True),
        Step("cnn_eval", M + ["eval.run_judge", "--backend", "cnn", "--cnn-run", "runs/cnn_resnet18_imagenet", "--data",
                              "data/synth", "--split", "test", "--limit", str(a.eval_limit), "--out", "preds/cnn.jsonl"],
             "score the CNN", optional=True),
    ]
    if a.ablations:
        s.append(Step("ablations", lambda c: ablations(c, a), "5 short runs from train/finetune_qlora_unsloth.ABLATIONS "
                      "(rank 4/16/64, language-only, 4-bit QLoRA), 200 steps each", optional=True))
    s.append(Step("evaluate", lambda c: evaluate(c, a), "python -m eval.evaluate on every preds/*.jsonl that exists "
                  f"-> reports/hfjobs (price {a.price_per_hour} $/h, labelled {a.flavor_label})", final=True))
    info = {"flavor": f"{FLAVOR} (recommended), timeout {TIMEOUT_H:g}h  (NVIDIA L4, not a T4)", "model": a.model_id}
    secrets = {"HF_TOKEN": not a.no_upload}
    return ctx, s, info, secrets


def _py(ctx: dict, code: str) -> str:
    return subprocess.run([PY, "-c", code], cwd=ctx["repo"], capture_output=True, text=True, check=True).stdout.strip()


def resolve_model(ctx: dict) -> None:
    v = _py(ctx, "import transformers; print(transformers.__version__)")
    print("transformers", v)
    if "Qwen3.5" in ctx["model_id"] and int(v.split(".")[0]) < 5:
        print("transformers < 5: falling back to", FALLBACK_MODEL)
        ctx["model_id"] = FALLBACK_MODEL


def ablations(ctx: dict, a) -> None:
    runs = json.loads(_py(ctx, "import json; from train.finetune_qlora_unsloth import ABLATIONS, ablation_args; "
                               "print(json.dumps([(ab['name'], ablation_args(ab, 'data/synth', 'outputs/ablations', "
                               "max_steps=200, eval_limit=200)) for ab in ABLATIONS]))"))
    for name, args in runs:
        st = run_cmd([PY, "train/finetune_qlora_unsloth.py", "--model-id", ctx["model_id"], "--image-size",
                      str(a.image_size), *args], ctx["repo"], Path(ctx["stage"]) / "logs" / f"ablation_{name}.log", remaining_s(ctx))
        print(name, st)
    preds = [f"{n}=preds/abl_{n}.jsonl" for n, _ in runs if (Path(ctx["repo"]) / f"preds/abl_{n}.jsonl").exists()]
    if preds:
        argv = [*M, "eval.evaluate", "--data", "data/synth", "--split", "test", "--out", "reports/ablations", "--no-trivial"]
        for p in preds:
            argv += ["--pred", p]
        run_cmd(argv, ctx["repo"], Path(ctx["stage"]) / "logs" / "ablation_eval.log", remaining_s(ctx))


def evaluate(ctx: dict, a) -> None:
    label = "TryOn-Judge " + _py(ctx, "from train.finetune_qlora_unsloth import method_label; print(method_label('16bit'))")
    systems = [("CNN ResNet18 (ImageNet)", "preds/cnn.jsonl"), ("Base VLM zero-shot", "preds/zeroshot.jsonl"),
               (label, "preds/finetuned.jsonl")]
    argv = [*M, "eval.evaluate", "--data", "data/synth", "--split", "test", "--out", "reports/hfjobs"]
    for n, p in systems:
        if (Path(ctx["repo"]) / p).exists():
            argv += ["--pred", f"{n}={p}", "--price", f"{n}={a.price_per_hour}"]
    argv += ["--note", f"Synthetic test split, HF Jobs {a.flavor_label} (not a T4). Model: {ctx['model_id']}."]
    st = run_cmd(argv, ctx["repo"], Path(ctx["stage"]) / "logs" / "evaluate.log", remaining_s(ctx))
    if st != "ok":
        raise RuntimeError(st)


def collect(ctx: dict, stage: Path) -> None:
    copy_globs(ctx["repo"], ["reports/hfjobs/**/*", "reports/ablations/**/*", "preds/*.jsonl",
                             "outputs/tryon-judge/*.json", "outputs/tryon-judge/lora/*",
                             "outputs/ablations/*/train_stats.json", "runs/cnn_resnet18_imagenet/*.json"], stage, max_mb=500)
    copy_globs(ctx["repo"], ["outputs/tryon-judge/gguf/*.gguf"], stage, max_mb=4000)


def main(argv=None) -> int:
    ap = base_parser(NAME, FLAVOR, TIMEOUT_H)
    ap.set_defaults(reserve_min=5)  # keep time for eval.evaluate
    ap.add_argument("--model-id", default="unsloth/Qwen3.5-2B")
    ap.add_argument("--n-images", type=int, default=3000)
    ap.add_argument("--shoe-frac", type=float, default=0.0)
    ap.add_argument("--image-size", type=int, default=384)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--eval-limit", type=int, default=300)
    ap.add_argument("--price-per-hour", type=float, default=0.80, help="$/h for cost per 1000 judgements (l4x1 list price)")
    ap.add_argument("--ablations", action="store_true", help="also run the 5 ablation runs (needs more time than 3h with the main run)")
    ap.add_argument("--gguf", default=None, help="e.g. q4_k_m: also export GGUF (large upload)")
    a = ap.parse_args(argv)
    ctx, steps, info, secrets = build(a)
    return execute(a, ctx, steps, secrets, collect, info)


if __name__ == "__main__":
    sys.exit(entry(main))
