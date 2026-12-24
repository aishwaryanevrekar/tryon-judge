"""hf_jobs/run_job.py --dry-run prints the Hugging Face Jobs plan with no GPU, no network and no huggingface_hub,
and every command in the plan points at a module or script that exists in this repo."""
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "hf_jobs" / "run_job.py"

# Runs the script as __main__ with sockets disabled, then checks huggingface_hub was never imported.
GUARD = textwrap.dedent("""
    import runpy, socket, sys
    def _no_net(*a, **k):
        raise RuntimeError("network access during --dry-run")
    socket.socket.connect = _no_net
    socket.create_connection = _no_net
    sys.argv = sys.argv[1:]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
        code = 0
    except SystemExit as e:
        code = e.code
    assert "huggingface_hub" not in sys.modules, "--dry-run imported huggingface_hub"
    sys.exit(code)
""")


def dry(tmp_path, *args, check=True):
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "ROBOFLOW_API_KEY", "REPO_URL")}
    r = subprocess.run([sys.executable, "-c", GUARD, str(SCRIPT), "--dry-run", "--repo-dir", str(ROOT),
                        "--workdir", str(tmp_path), *args], capture_output=True, text=True, env=env, timeout=120, check=False)
    if check:
        assert r.returncode == 0, r.stdout + r.stderr
    return r


def plan(tmp_path, *args):
    return json.loads(dry(tmp_path, "--json", *args).stdout)


def load_job():
    spec = importlib.util.spec_from_file_location("hf_run_job", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


def assert_targets_exist(p):
    """Every `python -m pkg.mod`, `python path/script.py` and executed notebook in the plan exists in the checkout."""
    checked = 0
    for st in p["steps"]:
        argv, cwd = st["argv"], Path(st["cwd"])
        if not argv:
            continue
        if "--exec-notebook" in argv:
            nb = Path(argv[argv.index("--exec-notebook") + 1])
            assert nb.exists(), f"{st['step']}: no notebook {nb}"
            checked += 1
        elif "-m" in argv[:3]:
            mod = argv[argv.index("-m") + 1]
            if mod == "pip":  # installed tool, not a project module
                continue
            base = cwd / Path(*mod.split("."))
            assert base.with_suffix(".py").exists() or (base / "__init__.py").exists(), f"{st['step']}: no module {mod} in {cwd}"
            checked += 1
        elif len(argv) > 1 and argv[1].endswith(".py") and not argv[1].endswith("run_job.py"):
            assert (cwd / argv[1]).exists(), f"{st['step']}: no script {argv[1]} in {cwd}"
            checked += 1
    assert checked, "plan has no repo commands"


def test_dry_run_prints_plan_without_secrets(tmp_path):
    out = dry(tmp_path, *DEFAULT_ARGS).stdout
    assert "DRY RUN" in out and "MISSING" in out  # secrets are reported, never required, in a dry run
    for name in EXPECTED_STEPS:
        assert f"] {name}" in out, name


def test_plan_commands_exist_in_repo(tmp_path):
    p = plan(tmp_path, *DEFAULT_ARGS)
    assert p["ctx"]["out_repo"].endswith("-results") and p["ctx"]["repo_url"].startswith("https://github.com/aishwaryanevrekar/")
    assert_targets_exist(p)


def test_budget_defaults_below_timeout():
    job = load_job()
    a = job.base_parser("x", "t4-small", 2.0).parse_args([])
    job.make_ctx(a, "x")
    assert a.budget_min == 110


def test_copy_globs_skips_large_files(tmp_path):
    job = load_job()
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "a").mkdir(parents=True)
    (src / "a" / "small.json").write_text("{}")
    (src / "a" / "big.bin").write_bytes(b"0" * 2_000_000)
    got = job.copy_globs(src, ["a/*"], dst, max_mb=1)
    assert got == [str(Path("a") / "small.json")] and not (dst / "a" / "big.bin").exists()


# ---- TryOn-Judge specifics ----
DEFAULT_ARGS = ()
EXPECTED_STEPS = ["clone", "install", "resolve_model", "synth", "zeroshot", "finetune", "cnn_train", "cnn_eval", "evaluate"]


def test_finetune_flags_exist_in_training_script(tmp_path):
    p = plan(tmp_path, "--gguf", "q4_k_m", "--ablations")
    ft = next(s for s in p["steps"] if s["step"] == "finetune")["argv"]
    src = (ROOT / "train" / "finetune_qlora_unsloth.py").read_text()
    for flag in [x for x in ft if x.startswith("--")]:
        assert f'"{flag}"' in src, flag
    assert "ablations" in [s["step"] for s in p["steps"]]
    for name in ("ABLATIONS", "def ablation_args", "def method_label", "FALLBACK_MODEL = \"unsloth/Qwen3-VL-2B-Instruct\""):
        assert name in src


def test_l4_is_labelled_not_t4(tmp_path):
    out = dry(tmp_path).stdout
    assert "l4x1" in out and "not a T4" in out
