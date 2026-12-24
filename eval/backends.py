"""Inference backends. Every judge maps an image path -> JudgeOutput with the same schema.

* ``CNNJudge``            – the torchvision baseline (CPU).
* ``OpenAICompatJudge``   – any OpenAI-compatible chat endpoint with image input: llama.cpp
                             ``llama-server`` (GGUF + mmproj, CPU), vLLM, Ollama's /v1, LM Studio, ...
* ``TransformersVLMJudge`` – Hugging Face transformers (GPU recommended), optional LoRA adapter.
* ``ICLJudge`` (eval/icl.py) – training-free: a frozen VLM behind an OpenAI-compatible endpoint, prompted with
                             CLIP/SigLIP-retrieved labelled demos incl. counterfactual twins (ArtifactLens-style).

Heavy dependencies are imported lazily so the module imports on a bare CPU box.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from core.schema import DEFECTS, JUDGE_PROMPT, ParsedJudgement, parse_judgement, vector_to_defects


@dataclass
class JudgeOutput:
    raw: str
    parsed: ParsedJudgement
    latency_s: float
    extra: dict = field(default_factory=dict)

    def to_row(self, rec_id: str) -> dict:
        return {"id": rec_id, "raw": self.raw, "latency_s": round(self.latency_s, 5),
                "parsed": self.parsed.to_dict(), **({"extra": self.extra} if self.extra else {})}


def _load_image(img) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    with Image.open(img) as im:
        return im.convert("RGB")


# ----------------------------------------------------------------------------- CNN
class CNNJudge:
    name = "cnn"

    def __init__(self, run_dir: str | Path, threads: int | None = None):
        import torch

        from baseline.data import eval_transform
        from baseline.model import build_model

        run_dir = Path(run_dir)
        self.cfg = json.loads((run_dir / "config.json").read_text())
        self.model = build_model(self.cfg["arch"], pretrained=False)
        self.model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
        self.model.eval()
        self.tf = eval_transform(self.cfg["img_size"])
        self.thresholds = self.cfg.get("thresholds", [0.5] * len(DEFECTS))
        if threads:
            torch.set_num_threads(threads)
        self._torch = torch

    def probs(self, img) -> list[float]:
        x = self.tf(_load_image(img)).unsqueeze(0)
        with self._torch.no_grad():
            logits, _ = self.model(x)
        return self._torch.sigmoid(logits)[0].tolist()

    def judge(self, img) -> JudgeOutput:
        t0 = time.perf_counter()
        p = self.probs(img)
        return self.output(p, time.perf_counter() - t0)

    def output(self, p: list[float], dt: float) -> JudgeOutput:
        defects = vector_to_defects([pi >= t for pi, t in zip(p, self.thresholds)])
        reason = "CNN defect probabilities: " + ", ".join(f"{d}={pi:.2f}" for d, pi in zip(DEFECTS, p))
        raw = json.dumps({"verdict": "fail" if defects else "pass", "defects": defects, "reason": reason})
        return JudgeOutput(raw, parse_judgement(raw), dt, {"probs": [round(x, 4) for x in p]})


# ----------------------------------------------------------------------------- OpenAI-compatible
def image_to_data_url(img, max_side: int = 768, fmt: str = "JPEG") -> str:
    im = _load_image(img)
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format=fmt, quality=92)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


class OpenAICompatJudge:
    """POST {base_url}/chat/completions. For llama.cpp:

        llama-server -m tryon-judge-Q4_K_M.gguf --mmproj mmproj-F16.gguf --port 8080
        python -m eval.run_judge --backend openai --base-url http://localhost:8080/v1 ...
    """
    name = "openai"

    def __init__(self, base_url: str, model: str = "tryon-judge", api_key: str | None = None,
                 max_tokens: int = 160, temperature: float = 0.0, json_mode: bool = False, timeout: float = 120):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "sk-no-key")
        self.max_tokens, self.temperature, self.json_mode, self.timeout = max_tokens, temperature, json_mode, timeout

    prompt = JUDGE_PROMPT

    def messages(self, img) -> tuple[list[dict], dict]:
        """Chat messages for one judgement, plus extra info to log with the prediction."""
        return [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_to_data_url(img)}},
            {"type": "text", "text": self.prompt}]}], {}

    def payload(self, img) -> dict:
        return self._body(self.messages(img)[0])

    def _body(self, messages: list[dict]) -> dict:
        body = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                "messages": messages}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        return body

    def judge(self, img) -> JudgeOutput:
        messages, info = self.messages(img)  # retrieval time (ICL) is part of the judgement's latency
        t0 = time.perf_counter()
        data = json.dumps(self._body(messages)).encode()
        req = urllib.request.Request(self.url, data=data, method="POST", headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            resp = json.loads(r.read().decode())
        dt = time.perf_counter() - t0 + info.pop("_prep_s", 0.0)
        text = resp["choices"][0]["message"].get("content") or ""
        usage = resp.get("usage", {})
        extra = {**info, **({"usage": usage} if usage else {})}
        return JudgeOutput(text, parse_judgement(text), dt, extra)


# ----------------------------------------------------------------------------- transformers
class TransformersVLMJudge:
    """Zero-shot base model or base + LoRA adapter (or a merged fine-tuned checkpoint)."""
    name = "transformers"

    def __init__(self, model_id: str, adapter: str | None = None, load_in_4bit: bool = False,
                 max_new_tokens: int = 160, device_map: str = "auto"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        kw = {"device_map": device_map, "torch_dtype": torch.bfloat16 if torch.cuda.is_available() and
              torch.cuda.is_bf16_supported() else (torch.float16 if torch.cuda.is_available() else torch.float32)}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=kw["torch_dtype"])
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self._torch = torch

    def judge(self, img) -> JudgeOutput:
        im = _load_image(img)
        messages = [{"role": "user", "content": [{"type": "image", "image": im},
                                                 {"type": "text", "text": JUDGE_PROMPT}]}]
        inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors="pt").to(self.model.device)
        t0 = time.perf_counter()
        with self._torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        if self._torch.cuda.is_available():
            self._torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return JudgeOutput(text, parse_judgement(text), dt)


BACKENDS = ("cnn", "openai", "transformers", "icl")


def add_backend_args(ap) -> None:
    """Shared CLI flags for every script that builds a judge (run_judge, score_run, anchorbench scorer)."""
    ap.add_argument("--cnn-run", help="CNN run dir (config.json + best.pt)")
    ap.add_argument("--base-url", help="OpenAI-compatible base URL, e.g. http://localhost:8080/v1 (openai, icl)")
    ap.add_argument("--model", help="HF model id / served model name")
    ap.add_argument("--adapter", help="LoRA adapter dir for --backend transformers")
    ap.add_argument("--load-in-4bit", action="store_true", help="transformers backend: 4-bit (ablation only)")
    ap.add_argument("--json-mode", action="store_true", help="send response_format=json_object (if server supports)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--icl-bank", help="icl: labelled synth dataset dir used as the demo pool")
    ap.add_argument("--icl-split", default="train", help="icl: split of --icl-bank to retrieve from")
    ap.add_argument("--icl-k", type=int, default=8, help="icl: number of in-context demos")
    ap.add_argument("--icl-bank-limit", type=int, default=None, help="icl: cap the demo pool size")
    ap.add_argument("--embedder", default="pixel",
                    help="icl retrieval embedder: pixel (no download) | clip | siglip | hf:<model id>")
    ap.add_argument("--no-counterfactuals", action="store_true", help="icl: plain top-k, no opposite-label twins")


def judge_kwargs(a) -> dict:
    return {k: getattr(a, k, None) for k in ("cnn_run", "base_url", "model", "adapter", "load_in_4bit", "json_mode",
                                             "threads", "icl_bank", "icl_split", "icl_k", "icl_bank_limit",
                                             "embedder", "no_counterfactuals")}


def build_judge(backend: str, **kw):
    if backend == "cnn":
        return CNNJudge(kw["cnn_run"], threads=kw.get("threads"))
    if backend == "openai":
        return OpenAICompatJudge(kw["base_url"], kw.get("model") or "tryon-judge", json_mode=kw.get("json_mode", False))
    if backend == "transformers":
        return TransformersVLMJudge(kw["model"], adapter=kw.get("adapter"), load_in_4bit=kw.get("load_in_4bit", False))
    if backend == "icl":
        from eval.icl import DemoBank, ICLJudge, build_embedder
        bank = DemoBank.from_dataset(kw["icl_bank"], kw.get("icl_split") or "train",
                                     build_embedder(kw.get("embedder") or "pixel"),
                                     counterfactuals=not kw.get("no_counterfactuals", False),
                                     limit=kw.get("icl_bank_limit"))
        return ICLJudge(kw["base_url"], bank, model=kw.get("model") or "tryon-judge", k=kw.get("icl_k") or 8,
                        counterfactual=not kw.get("no_counterfactuals", False), json_mode=kw.get("json_mode", False))
    raise ValueError(f"unknown backend {backend}")
