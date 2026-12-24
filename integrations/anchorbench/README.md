# AnchorBench × TryOn-Judge

[AnchorBench](https://github.com/aishwaryanevrekar/anchorbench) measures *where* a browser AR try-on anchors a
ring, earring or shoe (PCK, jitter, occlusion errors, FPS). TryOn-Judge measures *whether the rendered frame looks
right*. Together they form one loop: a tracker, a benchmark, and a learned QA judge.

| File | What it does |
|---|---|
| `score_frames.py` | Judges every rendered AnchorBench frame, reports fail rate overall and per protocol segment (`s01` static … `s05` occlusion), writes JSON + a markdown summary (also to `$GITHUB_STEP_SUMMARY`), exits 1 if the gate fails. |
| `tryon-judge-gate.yml` | A GitHub Actions job to copy into the AnchorBench repo. It uses this script (the same gate logic as `eval/score_run.py`) as a CI check on pull requests. |

```bash
# 1) record the AnchorBench app (index.html) and extract frames named by segment
ffmpeg -i ring_session.mp4 -vf fps=10 frames/ring/s01_%05d.png
# 2) judge them (any backend: cnn | openai (GGUF via llama.cpp) | transformers | icl)
python -m integrations.anchorbench.score_frames --frames frames/ring --mode ring \
    --backend openai --base-url http://localhost:8080/v1 --max-fail-rate 0.10 --max-segment-fail-rate 0.25 \
    --labels ../anchorbench/bench/labels_ring.json --out reports/anchorbench_ring.json --markdown reports/anchorbench_ring.md
```

The same frames, hand-labelled with `python -m eval.label_cli --images frames/ring --out labels/human.csv`, are
what the README's "Real frames and human agreement" table needs.

**Caveats.** The judges are trained on flat synthetic composites, so on real AnchorBench frames the absolute fail
rate is not trustworthy until the human-agreement table exists. Use the gate to catch *regressions* between AnchorBench
versions (same frames, same judge). Bags are not in the defect taxonomy (`--mode bag` exits 2). Shoe frames are side
views in the synthetic generator (`--shoe-fraction`), while AnchorBench renders shoes from the user's camera angle,
so expect a larger domain gap for shoes.
