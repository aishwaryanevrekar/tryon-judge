# Plan: free CPU Hugging Face Space with the GGUF judge (llama.cpp)

Status: **planned, not deployed.** Nothing here has been run yet.

Why CPU and not ZeroGPU: a free CPU Space avoids using one of the account's two ZeroGPU slots, ZeroGPU hardware is not a
T4 (latency shown there would not match this project's T4/CPU numbers), and some free accounts in late 2026 reported not
being offered ZeroGPU or Gradio at all. The free CPU tier is reported as 2 vCPU / 16 GB RAM (secondary source, verify on
HF's pricing page).

## Layout

```
space/
  app.py            # = repo app.py, TRYON_JUDGE_BACKEND=openai, TRYON_JUDGE_BASE_URL=http://127.0.0.1:8080/v1
  start.sh          # launches llama-server in the background, waits for /health, then python app.py
  Dockerfile        # Docker SDK Space: llama.cpp server binary + python deps
  samples/          # the 20 synthetic sample frames (examples gallery)
```

1. **Artefacts.** After the notebook: `tryon-judge-Q4_K_M.gguf` (language model) and `mmproj-F16.gguf` (vision
   projector) pushed to an HF model repo with a model card (base-model licence, training config, per-defect F1,
   synthetic-to-real gap, intended use = QA signal, not a product decision).
2. **Server.** `llama-server -m tryon-judge-Q4_K_M.gguf --mmproj mmproj-F16.gguf --port 8080 -c 4096 -t 2`.
   Download both files at start-up with `huggingface_hub.hf_hub_download` (cached in the Space's persistent storage if enabled).
3. **App.** The existing `app.py` already supports `TRYON_JUDGE_BACKEND=openai`. It shows the verdict, defect scores,
   raw JSON and the predicted defect box drawn on the frame.
4. **Expectations to state in the Space.** Latency is 2-vCPU CPU latency (expect seconds per image for a 2B model; measure it,
   don't guess). The judge was trained on synthetic composites. Add a "perturb me" slider later: re-render a sample with
   a chosen offset / scale / rotation via `synth.generate.generate_one(..., override=...)` and watch the verdict flip.
5. **Fallback.** If the GGUF projector export fails for Qwen3.5, deploy the Qwen3-VL-2B fallback's GGUF, or the ImageNet CNN
   (`TRYON_JUDGE_BACKEND=cnn`, about 10 ms per image on CPU, no boxes).

## Checks before linking the badge

* The chat template in the GGUF matches training (a wrong template / EOS is the usual cause of a worse export).
* The Space's own sample predictions match `preds/gguf_cpu.jsonl` from the notebook on the same frames.
* README badge: replace the "planned" Space badge with the real URL.
