"""Dataset utilities shared by the CNN baseline and the eval harness."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from core.schema import DEFECTS

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
N_AUX = 3  # regression targets: offset_norm, |log scale|, |rotation|/90


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_split(data_dir: str | Path, split: str) -> list[dict]:
    recs = read_jsonl(Path(data_dir) / f"{split}.jsonl")
    for r in recs:
        r["_abs_image"] = str(Path(data_dir) / r["image"])
    return recs


def label_vector(rec: dict) -> np.ndarray:
    return np.array([rec["labels"][d] for d in DEFECTS], dtype=np.float32)


def aux_targets(rec: dict) -> np.ndarray:
    p = rec.get("params", {})
    if not p:
        return np.zeros(N_AUX, dtype=np.float32)
    rot = abs(p["rotation_deg"]) / 90.0 if p.get("rotation_applicable") else 0.0
    return np.array([p["offset_norm"], abs(math.log(p["scale"])), rot], dtype=np.float32)


def make_torch_dataset(records: list[dict], img_size: int = 224, train: bool = False):
    import torch
    from torchvision import transforms as T

    tf = [T.Resize((img_size, img_size))]
    if train:
        tf += [T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2, 0.02)]
    tf += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    tf = T.Compose(tf)

    class _DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(records)

        def __getitem__(self, i):
            r = records[i]
            with Image.open(r["_abs_image"]) as im:
                x = tf(im.convert("RGB"))
            return x, torch.from_numpy(label_vector(r)), torch.from_numpy(aux_targets(r))

    return _DS()


def eval_transform(img_size: int = 224):
    from torchvision import transforms as T
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
