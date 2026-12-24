"""Score a folder of AnchorBench try-on frames with TryOn-Judge and gate CI on the result.

AnchorBench (the companion repo: browser ring / earring / shoe AR with MediaPipe + three.js) measures *where*
an accessory is anchored (PCK, jitter, occlusion errors). TryOn-Judge measures *whether the rendered frame looks
right*. This script closes the loop: it judges every rendered frame of an AnchorBench recording and reports
the fail rate overall and per protocol segment (``s01`` static, ``s02`` slow, ``s04`` fast, ``s05`` occlusion, ...).

Frames are rendered try-on composites, i.e. screen captures of the AnchorBench app with the accessory drawn
(e.g. ``ffmpeg -i recording.mp4 -vf fps=10 frames/s01_%05d.png``), named by segment as in AnchorBench's
``docs/BENCHMARK.md``. An AnchorBench ``anchorbench/labels@1`` JSON is optional: if given, its ``segment`` and
``static`` fields are used instead of the file-name prefix.

    python -m integrations.anchorbench.score_frames --frames ../anchorbench/frames/ring_run \\
        --mode ring --backend cnn --cnn-run runs/cnn_resnet18_imagenet \\
        --max-fail-rate 0.10 --max-segment-fail-rate 0.25 --out reports/anchorbench_ring.json

Exit code 0 = gate passed, 1 = gate failed, 2 = unsupported input (e.g. bag mode: not in the judge's taxonomy).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

from eval.backends import BACKENDS, add_backend_args, build_judge, judge_kwargs
from eval.run_judge import run
from eval.score_run import summarise

SUPPORTED_MODES = ("ring", "earring", "shoe")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")
SEGMENT_RE = re.compile(r"^(s\d+)")


def list_frames(frames_dir: str | Path) -> list[Path]:
    return sorted(p for p in Path(frames_dir).iterdir() if p.suffix.lower() in IMAGE_EXT)


def segments_from_labels(labels_path: str | Path | None) -> dict[str, dict]:
    """file name -> {"segment", "static"} from an AnchorBench labels@1 file (empty if not given)."""
    if not labels_path:
        return {}
    data = json.loads(Path(labels_path).read_text())
    if data.get("schema") != "anchorbench/labels@1":
        raise ValueError(f"{labels_path}: expected schema anchorbench/labels@1, got {data.get('schema')!r}")
    return {f["file"]: {"segment": f.get("segment"), "static": bool(f.get("static", False))}
            for f in data.get("frames", [])}


def segment_of(name: str, label_info: dict[str, dict]) -> str:
    info = label_info.get(name)
    if info and info.get("segment"):
        return str(info["segment"])
    m = SEGMENT_RE.match(name)
    return m.group(1) if m else "all"


def per_segment(rows: list[dict], frame_names: dict[str, str], label_info: dict[str, dict]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[segment_of(frame_names[r["id"]], label_info)].append(r)
    return {seg: summarise(rs) for seg, rs in sorted(groups.items())}


def gate(summary: dict, max_fail_rate: float, max_segment_fail_rate: float | None) -> tuple[bool, list[str]]:
    reasons = []
    if summary["fail_rate"] > max_fail_rate:
        reasons.append(f"overall fail rate {summary['fail_rate']:.3f} > {max_fail_rate}")
    if max_segment_fail_rate is not None:
        for seg, s in summary["segments"].items():
            if s["fail_rate"] > max_segment_fail_rate:
                reasons.append(f"segment {seg} fail rate {s['fail_rate']:.3f} > {max_segment_fail_rate}")
    return not reasons, reasons


def to_markdown(s: dict) -> str:
    head = "✅ passed" if s["passed"] else "❌ failed"
    L = [f"### TryOn-Judge on AnchorBench `{s['mode']}` frames: {head}", "",
         f"Judge: `{s['backend']}` · frames: {s['frames']} · fail rate **{s['fail_rate']:.3f}** "
         f"(gate ≤ {s['threshold']})", "",
         "| Segment | Frames | Fail | Invalid | Fail rate | Top defects |", "|---|---|---|---|---|---|"]
    for seg, x in s["segments"].items():
        top = ", ".join(f"{k} ({v})" for k, v in sorted(x["defect_counts"].items(), key=lambda kv: -kv[1])[:3]) or "–"
        L.append(f"| {seg} | {x['frames']} | {x['fail']} | {x['invalid']} | {x['fail_rate']:.3f} | {top} |")
    if s["gate_reasons"]:
        L += ["", "Gate: " + "; ".join(s["gate_reasons"])]
    L += ["", "_Judge trained on synthetic composites: treat this as a regression signal between AnchorBench "
              "versions, not an absolute quality score._"]
    return "\n".join(L) + "\n"


def score_frames(judge, frames_dir: str | Path, mode: str, preds_path: str | Path, labels: str | None = None,
                 max_fail_rate: float = 0.1, max_segment_fail_rate: float | None = None,
                 backend_name: str = "?") -> dict:
    frames = list_frames(frames_dir)
    if not frames:
        raise SystemExit(f"no frames in {frames_dir}")
    label_info = segments_from_labels(labels)
    ids = {f"{p.stem}": p.name for p in frames}
    run(judge, [(p.stem, str(p)) for p in frames], str(preds_path), warmup=0, log_every=0)
    rows = [json.loads(line) for line in open(preds_path)]
    s = summarise(rows)
    s.update({"mode": mode, "backend": backend_name, "frames_dir": str(frames_dir),
              "segments": per_segment(rows, ids, label_info), "threshold": max_fail_rate,
              "segment_threshold": max_segment_fail_rate, "predictions": str(preds_path)})
    s["passed"], s["gate_reasons"] = gate(s, max_fail_rate, max_segment_fail_rate)
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="folder of rendered AnchorBench try-on frames")
    ap.add_argument("--mode", required=True, choices=SUPPORTED_MODES + ("bag",))
    ap.add_argument("--labels", help="optional AnchorBench labels@1 JSON (segment / static per frame)")
    ap.add_argument("--backend", choices=BACKENDS, default="cnn")
    add_backend_args(ap)
    ap.add_argument("--max-fail-rate", type=float, default=0.10)
    ap.add_argument("--max-segment-fail-rate", type=float, default=None)
    ap.add_argument("--out", default="reports/anchorbench_score.json")
    ap.add_argument("--markdown", default=None, help="also write a markdown summary here")
    a = ap.parse_args(argv)
    if a.mode == "bag":
        print("bag frames are not covered by TryOn-Judge's defect taxonomy yet (ring / earring / shoe only)",
              file=sys.stderr)
        return 2
    judge = build_judge(a.backend, **judge_kwargs(a))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    s = score_frames(judge, a.frames, a.mode, out.with_suffix(".preds.jsonl"), a.labels, a.max_fail_rate,
                     a.max_segment_fail_rate, a.backend)
    out.write_text(json.dumps(s, indent=2))
    md = to_markdown(s)
    if a.markdown:
        Path(a.markdown).write_text(md)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(md)
    print(md)
    return 0 if s["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
