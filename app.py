"""TryOn-Judge Gradio demo (Hugging Face Space compatible).

Backend selection via environment variables:
  TRYON_JUDGE_BACKEND = cnn (default) | openai | transformers
  (CPU Space plan: openai backend -> a llama.cpp llama-server with the GGUF judge; see docs/space_plan.md)
  TRYON_JUDGE_CNN_RUN = runs/cnn_resnet18          (cnn)
  TRYON_JUDGE_BASE_URL = http://localhost:8080/v1  (openai: llama.cpp server / any compatible endpoint)
  TRYON_JUDGE_MODEL   = unsloth/Qwen3.5-2B          (transformers / openai model name)
  TRYON_JUDGE_ADAPTER = aishwaryanevrekar/tryon-judge-lora     (transformers, optional LoRA)

    python app.py           # then open http://127.0.0.1:7860
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from core.schema import DEFECT_DESCRIPTIONS, DEFECTS

ROOT = Path(__file__).resolve().parent
_JUDGE = None


def get_judge():
    global _JUDGE
    if _JUDGE is None:
        from eval.backends import build_judge
        backend = os.environ.get("TRYON_JUDGE_BACKEND", "cnn")
        _JUDGE = build_judge(
            backend,
            cnn_run=os.environ.get("TRYON_JUDGE_CNN_RUN", str(ROOT / "runs" / "cnn_resnet18")),
            base_url=os.environ.get("TRYON_JUDGE_BASE_URL", "http://localhost:8080/v1"),
            model=os.environ.get("TRYON_JUDGE_MODEL", "unsloth/Qwen3.5-2B"),
            adapter=os.environ.get("TRYON_JUDGE_ADAPTER") or None,
        )
    return _JUDGE


def draw_bbox(img, bbox):
    """Overlay a judge's 0..1000-grid box on a copy of the image (None -> unchanged copy)."""
    from PIL import ImageDraw

    from core.schema import BBOX_SCALE
    out = img.convert("RGB").copy()
    if bbox:
        w, h = out.size
        box = [bbox[0] * w / BBOX_SCALE, bbox[1] * h / BBOX_SCALE, bbox[2] * w / BBOX_SCALE, bbox[3] * h / BBOX_SCALE]
        ImageDraw.Draw(out).rectangle(box, outline=(236, 70, 71), width=max(2, w // 150))
    return out


def judge_image(img):
    if img is None:
        return "Upload a try-on frame first.", {}, "", "", None
    try:
        res = get_judge().judge(img)
    except Exception as e:  # noqa: BLE001
        return f"Backend error: {e}", {}, "", "", None
    p = res.parsed
    if not p.valid:
        return "⚠️ Judge output was not valid JSON", {}, p.reason, res.raw, None
    head = ("✅ PASS — render looks plausible" if p.verdict == "pass"
            else "❌ FAIL — " + ", ".join(d.replace("_", " ") for d in p.defects or ["unspecified defect"]))
    probs = res.extra.get("probs")
    scores = ({d: float(x) for d, x in zip(DEFECTS, probs)} if probs
              else {d: float(d in p.defects) for d in DEFECTS})
    raw_txt = json.dumps(json.loads(res.raw), indent=2) if p.strict_valid else res.raw
    return head, scores, p.reason, raw_txt, draw_bbox(img, p.bbox)


def build_ui():
    import gradio as gr

    examples = sorted(str(p) for p in (ROOT / "samples").glob("*.jpg"))[:12]
    with gr.Blocks(title="TryOn-Judge") as demo:
        gr.Markdown("# TryOn-Judge\nAutomated QA for accessory virtual try-on: upload a frame with a ring, earring "
                    "or shoe and get a pass/fail verdict with defect types and (VLM judges) a defect box.\n\n"
                    + "\n".join(f"- **{d}** — {t}" for d, t in DEFECT_DESCRIPTIONS.items())
                    + f"\n\n_Backend: `{os.environ.get('TRYON_JUDGE_BACKEND', 'cnn')}`. Trained on synthetic "
                      "composites; expect a synthetic-to-real gap._")
        with gr.Row():
            inp = gr.Image(type="pil", label="Try-on frame")
            with gr.Column():
                verdict = gr.Markdown()
                scores = gr.Label(label="Defect scores", num_top_classes=len(DEFECTS))
                reason = gr.Textbox(label="Reason", lines=2)
                raw = gr.Code(label="Raw judge output", language="json")
                boxed = gr.Image(type="pil", label="Defect box (VLM judges only)")
        btn = gr.Button("Judge", variant="primary")
        btn.click(judge_image, inp, [verdict, scores, reason, raw, boxed])
        inp.upload(judge_image, inp, [verdict, scores, reason, raw, boxed])
        if examples:
            gr.Examples(examples, inp)
    return demo


if __name__ == "__main__":
    build_ui().launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
