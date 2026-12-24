"""Training-free baseline: in-context-learning judge with retrieved labelled demos (ArtifactLens-style).

ArtifactLens (Burgess et al., arXiv 2602.09475) showed that a *frozen* VLM, prompted with ~10 retrieved
labelled examples including counterfactual pairs (visually similar images with opposite labels), can match or
beat fine-tuned artifact detectors. This module asks the same question for TryOn-Judge: *do we need to
fine-tune at all?* It is a simplified reproduction: retrieval + counterfactual demos only. ArtifactLens' per-artifact
specialists (GroundingDINO crops) and COPRO prompt optimisation in DSPy are not implemented.

Pieces:

* ``PixelEmbedder``  – dependency-free colour-thumbnail + gradient embedding (CPU, no download). Good enough
                        for tests and as a weak retrieval baseline.
* ``HFEmbedder``     – CLIP / SigLIP image embeddings via transformers (``clip`` = openai/clip-vit-base-patch32,
                        ``siglip`` = google/siglip-base-patch16-224, or ``hf:<any id>``). Downloads weights.
* ``DemoBank``       – labelled pool (a synth split + its exact counterfactual twins, see synth/counterfactuals.py)
                        with cached, L2-normalised embeddings and similarity retrieval.
* ``ICLJudge``       – an ``OpenAICompatJudge`` whose request is a few-shot chat: k (image -> JSON) demo turns,
                        then the query image. Works with llama.cpp ``llama-server`` (multi-image), vLLM, Ollama /v1.

    python -m synth.counterfactuals --data data/synth --split train
    python -m eval.run_judge --backend icl --base-url http://localhost:8080/v1 --icl-bank data/synth \\
        --embedder siglip --icl-k 8 --data data/synth --split test --out preds/icl_k8.jsonl
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

from core.schema import JUDGE_PROMPT, JUDGE_PROMPT_CLS
from eval.backends import OpenAICompatJudge, _load_image, image_to_data_url

HF_ALIASES = {"clip": "openai/clip-vit-base-patch32", "siglip": "google/siglip-base-patch16-224"}


# ----------------------------------------------------------------------------- embedders
def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


class PixelEmbedder:
    """32x32 colour thumbnail + 16x16 gradient-magnitude map, mean-centred per image. No weights."""
    name = "pixel"

    def embed(self, images) -> np.ndarray:
        out = []
        for im in images:
            im = _load_image(im)
            col = np.asarray(im.resize((32, 32), Image.BILINEAR), np.float32) / 255.0
            g = np.asarray(im.convert("L").resize((64, 64), Image.BILINEAR), np.float32) / 255.0
            gx, gy = np.diff(g, axis=1)[:-1, :], np.diff(g, axis=0)[:, :-1]
            mag = np.sqrt(gx ** 2 + gy ** 2)
            mag = mag[: (mag.shape[0] // 4) * 4, : (mag.shape[1] // 4) * 4]
            mag = mag.reshape(mag.shape[0] // 4, 4, mag.shape[1] // 4, 4).mean((1, 3))
            v = np.concatenate([(col - col.mean()).ravel(), 4.0 * (mag - mag.mean()).ravel()])
            out.append(v)
        return _l2(np.stack(out))


class HFEmbedder:
    """CLIP / SigLIP image tower via transformers (lazy import; downloads weights on first use)."""

    def __init__(self, model_id: str, device: str | None = None, batch_size: int = 32):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.model_id = model_id
        self.name = "hf-" + re.sub(r"[^A-Za-z0-9]+", "_", model_id)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()
        self.batch_size = batch_size
        self._torch = torch

    def embed(self, images) -> np.ndarray:
        images = [_load_image(i) for i in images]
        feats = []
        for i in range(0, len(images), self.batch_size):
            batch = self.processor(images=images[i:i + self.batch_size], return_tensors="pt").to(self.device)
            with self._torch.no_grad():
                f = self.model.get_image_features(**batch)
            if not isinstance(f, self._torch.Tensor):  # some versions return a model output
                f = getattr(f, "pooler_output", None) if getattr(f, "pooler_output", None) is not None else f[0]
            feats.append(f.float().cpu().numpy())
        return _l2(np.concatenate(feats))


def build_embedder(spec: str):
    if spec in (None, "", "pixel"):
        return PixelEmbedder()
    if spec in HF_ALIASES:
        return HFEmbedder(HF_ALIASES[spec])
    if spec.startswith("hf:"):
        return HFEmbedder(spec[3:])
    raise ValueError(f"unknown embedder {spec!r} (pixel | clip | siglip | hf:<model id>)")


# ----------------------------------------------------------------------------- demo bank
def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p) if line.strip()] if p.exists() else []


class DemoBank:
    def __init__(self, records: list[dict], embeddings: np.ndarray):
        assert len(records) == len(embeddings)
        self.records = records
        self.emb = _l2(embeddings) if len(records) else np.zeros((0, 1), np.float32)
        self.by_id = {r["id"]: i for i, r in enumerate(records)}
        self.by_path = {str(Path(r["_abs_image"]).resolve()): i for i, r in enumerate(records)}
        # twin links in both directions (original <-> counterfactual)
        self.twin: dict[int, int] = {}
        for i, r in enumerate(records):
            j = self.by_id.get(r.get("counterfactual_of", ""))
            if j is not None:
                self.twin[i], self.twin[j] = j, i
        self.verdict = np.array([r["verdict"] == "fail" for r in records])

    @classmethod
    def from_dataset(cls, data: str | Path, split: str, embedder, counterfactuals: bool = True,
                     limit: int | None = None, cache: bool = True) -> "DemoBank":
        data = Path(data)
        recs = _read_jsonl(data / f"{split}.jsonl")[:limit] if limit else _read_jsonl(data / f"{split}.jsonl")
        if counterfactuals:
            keep = {r["id"] for r in recs}
            recs += [r for r in _read_jsonl(data / "counterfactuals" / f"{split}.jsonl")
                     if r.get("counterfactual_of") in keep]
        for r in recs:
            r["_abs_image"] = str(data / r["image"])
        key = hashlib.sha1("\n".join(r["id"] for r in recs).encode()).hexdigest()[:10]
        cache_path = data / f"emb_{embedder.name}_{split}_{key}.npy"
        if cache and cache_path.exists():
            emb = np.load(cache_path)
        else:
            emb = embedder.embed([r["_abs_image"] for r in recs]) if recs else np.zeros((0, 1), np.float32)
            if cache:
                np.save(cache_path, emb)
        bank = cls(recs, emb)
        bank.embedder = embedder
        return bank

    def retrieve(self, query_emb: np.ndarray, k: int = 8, exclude: set[int] = frozenset(),
                 counterfactual: bool = True) -> list[tuple[int, float]]:
        """Top-k demos by cosine similarity. With ``counterfactual``, demos come in opposite-label pairs:
        each retrieved neighbour is followed by its exact twin if it has one, else by the most similar
        bank item with the opposite verdict. Returned least-similar first (closest demo next to the query)."""
        if not len(self.records):
            return []
        sims = self.emb @ _l2(query_emb).ravel()
        order = [int(i) for i in np.argsort(-sims) if int(i) not in exclude]
        chosen: list[int] = []
        if not counterfactual:
            chosen = order[:k]
        else:
            for i in order:
                if len(chosen) >= k:
                    break
                if i in chosen:
                    continue
                chosen.append(i)
                if len(chosen) >= k:
                    break
                partner = self.twin.get(i)
                if partner is None or partner in exclude or partner in chosen:
                    partner = next((j for j in order if self.verdict[j] != self.verdict[i] and j not in chosen),
                                   None)
                if partner is not None:
                    chosen.append(partner)
        # keep pairs adjacent, most similar pair last
        chosen = chosen[:k]
        pairs = [chosen[n:n + 2] for n in range(0, len(chosen), 2)] if counterfactual else [[c] for c in chosen]
        pairs.sort(key=lambda p: max(sims[i] for i in p))
        return [(i, float(sims[i])) for p in pairs for i in p]

    def exclusions_for(self, image_path) -> set[int]:
        """Never show the query itself (or its twin) as a demo when the query comes from the bank split."""
        try:
            i = self.by_path.get(str(Path(image_path).resolve()))
        except TypeError:  # PIL image: nothing to exclude by path
            return set()
        if i is None:
            return set()
        return {i} | ({self.twin[i]} if i in self.twin else set())


# ----------------------------------------------------------------------------- judge
class ICLJudge(OpenAICompatJudge):
    name = "icl"

    def __init__(self, base_url: str, bank: DemoBank, model: str = "tryon-judge", k: int = 8,
                 counterfactual: bool = True, demo_max_side: int = 384, **kw):
        super().__init__(base_url, model=model, **kw)
        self.bank, self.k, self.counterfactual, self.demo_max_side = bank, k, counterfactual, demo_max_side
        v2 = any('"bbox"' in r.get("target", "") for r in bank.records)
        self.prompt = JUDGE_PROMPT if v2 else JUDGE_PROMPT_CLS
        self._demo_urls: dict[int, str] = {}

    def _demo_url(self, i: int) -> str:
        if i not in self._demo_urls:
            self._demo_urls[i] = image_to_data_url(self.bank.records[i]["_abs_image"], max_side=self.demo_max_side)
        return self._demo_urls[i]

    def messages(self, img) -> tuple[list[dict], dict]:
        t0 = time.perf_counter()
        q = self.bank.embedder.embed([img])[0]
        exclude = self.bank.exclusions_for(img) if not hasattr(img, "size") else set()
        demos = self.bank.retrieve(q, self.k, exclude, self.counterfactual)
        msgs: list[dict] = []
        intro = (self.prompt + "\n\nFirst, here are labelled examples of renders from the same system with the "
                 "correct answer. Similar-looking examples with opposite answers show which detail decides.")
        for n, (i, _) in enumerate(demos):
            text = (intro + "\n\nExample 1:") if n == 0 else f"Example {n + 1}:"
            msgs.append({"role": "user", "content": [{"type": "text", "text": text},
                                                     {"type": "image_url", "image_url": {"url": self._demo_url(i)}}]})
            msgs.append({"role": "assistant", "content": self.bank.records[i]["target"]})
        final = ("Now judge this render. " if demos else self.prompt + "\n\n") + "Answer with ONLY the JSON object."
        msgs.append({"role": "user", "content": [{"type": "text", "text": final},
                                                 {"type": "image_url",
                                                  "image_url": {"url": image_to_data_url(img)}}]})
        info = {"demos": [{"id": self.bank.records[i]["id"], "verdict": self.bank.records[i]["verdict"],
                           "sim": round(s, 4)} for i, s in demos],
                "_prep_s": time.perf_counter() - t0}
        return msgs, info
