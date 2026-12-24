# Run TryOn-Judge on Hugging Face Jobs

**Round 2 uses `prepare_data.py` (draws the pictures) and `run_v2.py` (trains and scores).** Both have run: see the [run log](../docs/run_log.md).
`upload_code.py` sends the code to the private data repo and `spend.py` adds up the cost. The rest of this page is about round 1's `run_job.py`,
which ran for 67.8 minutes on 22 December 2026 and cost about $0.90.

`hf_jobs/run_job.py` does the GPU part of `train/finetune_qlora_unsloth.ipynb` without Colab: it clones the repo, fetches the data with your
secrets, runs the project's own CLIs / notebook, and uploads the outputs to a **private** HF dataset repo
(`aishwaryanevrekar/tryon-judge-results` by default, created on first upload). It uploads after **every step**, and stops
starting new steps 10 min before the job timeout (`--budget-min`), so a run that hits the limit still leaves
its logs and partial results.

Steps (the repo's CLIs): `synth.generate` (3000 frames) → `eval.run_judge` zero-shot base VLM →
`train/finetune_qlora_unsloth.py` **LoRA on a 16-bit base** (r=16, 600 steps) + scoring of the test split →
`baseline.train_cnn` ImageNet ResNet18 + scoring → `eval.evaluate` → `reports/hfjobs/`. Like the notebook it
falls back to `unsloth/Qwen3-VL-2B-Instruct` if the installed transformers is < 5. Optional: `--ablations`
(the notebook's 5 short runs), `--gguf q4_k_m`. The hard-negative DPO and ICL sections stay notebook-only.

**This runs on an NVIDIA L4 (`l4x1`, 24 GB), not a T4.** The L4 has bf16, so training uses bf16 instead of
the T4's fp16. Latency, training time, VRAM and $/1k-judgement columns are L4 numbers and must be labelled
"L4 (HF Jobs)" wherever they appear; quality metrics are comparable.

## Before the first run (once)

1. HF account with **credit balance** (Jobs bill per minute against it).
2. `pip install -U huggingface_hub` then `hf auth login` (a token with write access; it is also the one
   `--secrets HF_TOKEN` passes into the job).
3. Secret: `HF_TOKEN` (upload; also used for model downloads). Check the model id and licence on the Hub.
4. Push this repo (including `hf_jobs/`) to `https://github.com/aishwaryanevrekar/tryon-judge`; the job clones it.
   Another fork or branch: `--repo-url https://github.com/<you>/tryon-judge --ref <branch>`.
5. Check the plan locally, no GPU, no network: `python hf_jobs/run_job.py --dry-run`

## Run it

Recommended: `l4x1`, timeout **3h**.

```
hf jobs uv run --flavor l4x1 --timeout 3h --secrets HF_TOKEN hf_jobs/run_job.py
```

`--price-per-hour 0.80` (default) feeds the l4x1 list price into the $/1k-judgements column.

Commands are on one line so they paste into bash, zsh and PowerShell alike (PowerShell: `$env:NAME` instead
of `$NAME`). Run them from the repo root. If `hf jobs uv run` does not accept a local path in your
`huggingface_hub` version, give the raw URL of the pushed script instead:
`https://raw.githubusercontent.com/aishwaryanevrekar/tryon-judge/main/hf_jobs/run_job.py`.

## Hardware, time and cost

| job | flavor | $/h | timeout | est. runtime (estimate) | est. cost (estimate) | worst case (timeout × price) |
|---|---|---|---|---|---|---|
| zero-shot + LoRA + CNN + eval | `l4x1` | $0.80 | 3 h | 1.5–3 h | $1.20–$2.40 | **$2.40** |

`--ablations` adds five 200-step runs and will not fit in 3 h together with the main run; run it as a
separate job (`--ablations` with a smaller `--max-steps`, or accept that the budget skips what does not fit).

Billing is per minute of runtime, so a job that fails early costs only the minutes it ran. **Worst case
= timeout × price**: the job is killed at the timeout. Runtimes in the table are the **estimates** made before the
run; the real one took 67.8 minutes. Record the real wall time from `run_manifest.json` (`elapsed_min`, per-step `minutes`).
Prices are the Dec 2026 list prices; `hf jobs hardware` shows the current flavors.

## Monitor, cancel

```
hf jobs ps                      # running jobs and their IDs
hf jobs logs -f <job_id>        # follow the log
hf jobs inspect <job_id>        # status, flavor, timeout
hf jobs cancel <job_id>         # stop it (billing stops with it)
```

Each step's output is also in `runs/<run_id>/logs/` of the results repo, uploaded as the job goes.

## Download the results

```
hf download aishwaryanevrekar/tryon-judge-results --repo-type dataset --include "runs/<run_id>/*" --local-dir hf_results
```

(or in Python: `from huggingface_hub import snapshot_download; snapshot_download("aishwaryanevrekar/tryon-judge-results", repo_type="dataset", allow_patterns="runs/<run_id>/*", local_dir="hf_results")`).
`<run_id>` is printed at the end of the job log (default: UTC start time + flavor, e.g. `20261221-140501-l4x1`).

## Fill the README from the outputs

There is no README patcher: take the rows from `runs/<run_id>/reports/hfjobs/report.md` (and `metrics.json`)
into the README results table, and `outputs/tryon-judge/train_stats.json` for training time / peak VRAM,
each marked **L4 (HF Jobs l4x1)**. To score the adapter again locally:
`python -m eval.run_judge --backend transformers --model <model_id> --adapter hf_results/runs/<run_id>/outputs/tryon-judge/lora --data data/synth --out preds/ft.jsonl`.

Only numbers that a run actually produced go into the README; leave the rest *TBD*.

## What the script uploads

`reports/hfjobs/` (report.md, metrics.json, plots), `preds/*.jsonl`, `outputs/tryon-judge/lora/` (adapter),
`outputs/tryon-judge/train_stats.json` + `trainer_log_history.json`, `runs/cnn_resnet18_imagenet/*.json`,
optional ablation stats and GGUF, `logs/`.

`run_manifest.json` records the repo commit, the arguments, the hardware label and each step's status and minutes.

## Options

`python hf_jobs/run_job.py -h` lists them. Common ones: `--repo-url`, `--ref`, `--out-repo`, `--run-id`,
`--budget-min`, `--no-upload`, `--dry-run [--json]`.

## Unverified

* CLI syntax checked against the huggingface_hub Jobs guide and the Hub "manage jobs" page (Dec 2026):
  `hf jobs run/uv run --flavor --timeout --secrets HF_TOKEN`, `ps`, `logs -f`, `inspect`, `cancel`, `hardware`.
  **Not confirmed there:** passing script arguments after the script in `hf jobs uv run`,
  `--secrets NAME=value` for secrets other than `HF_TOKEN`, and `hf download --include`.
  Check with `hf jobs uv run --help` before the first paid run.
* The script has run end to end only in `--dry-run`; the GPU path has not run yet.
* Qwen3.5 + transformers v5 + Unsloth versions resolved by a fresh install in the uv image.
