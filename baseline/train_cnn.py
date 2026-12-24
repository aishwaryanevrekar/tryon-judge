"""Train the CNN baseline on a synth dataset (CPU is fine).

    python -m baseline.train_cnn --data data/synth --out runs/cnn_resnet18 --epochs 8
    python -m baseline.train_cnn --data data/synth --out runs/cnn --pretrained   # ImageNet init (needs internet)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from baseline.data import load_split, make_torch_dataset
from baseline.model import ARCHS, build_model
from core.schema import DEFECTS


def evaluate_loader(model, loader, device="cpu"):
    import torch
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            logits, _ = model(x.to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def tune_thresholds(probs: np.ndarray, y: np.ndarray) -> list[float]:
    """Per-defect threshold maximising F1 on validation data (grid 0.1..0.9)."""
    out = []
    for j in range(y.shape[1]):
        best_t, best_f = 0.5, -1.0
        for t in np.linspace(0.1, 0.9, 17):
            p = probs[:, j] >= t
            tp = float((p & (y[:, j] == 1)).sum())
            fp = float((p & (y[:, j] == 0)).sum())
            fn = float((~p & (y[:, j] == 1)).sum())
            f = 2 * tp / max(1.0, 2 * tp + fp + fn)
            if f > best_f + 1e-9:
                best_t, best_f = float(t), f
        out.append(round(best_t, 3))
    return out


def train(data: str, out: str, arch: str = "resnet18", epochs: int = 8, batch_size: int = 32, lr: float = 1e-3,
          img_size: int = 224, pretrained: bool = False, aux_weight: float = 0.5, num_workers: int = 2,
          max_train: int | None = None, seed: int = 0, threads: int | None = None, tune: bool = True) -> dict:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    if threads:
        torch.set_num_threads(threads)
    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)

    tr = load_split(data, "train")
    va = load_split(data, "val")
    if max_train:
        tr = tr[:max_train]
    if not va:  # tiny datasets: fall back to evaluating on train
        va = tr
    dl_tr = torch.utils.data.DataLoader(make_torch_dataset(tr, img_size, train=True), batch_size=batch_size,
                                        shuffle=True, num_workers=num_workers,
                                        generator=torch.Generator().manual_seed(seed))
    dl_va = torch.utils.data.DataLoader(make_torch_dataset(va, img_size), batch_size=batch_size,
                                        num_workers=num_workers)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(arch, pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, epochs * len(dl_tr)))
    pos = np.stack([[r["labels"][d] for d in DEFECTS] for r in tr]).mean(0)
    pos_weight = torch.tensor(np.clip((1 - pos) / np.maximum(pos, 1e-3), 1.0, 5.0), dtype=torch.float32, device=dev)

    history, best_f1, t0 = [], -1.0, time.time()
    for ep in range(epochs):
        model.train()
        losses = []
        for x, y, aux in dl_tr:
            x, y, aux = x.to(dev), y.to(dev), aux.to(dev)
            logits, aux_pred = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
            loss = loss + aux_weight * F.smooth_l1_loss(aux_pred, aux)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        probs, yv = evaluate_loader(model, dl_va, dev)
        pred = probs >= 0.5
        tp = (pred & (yv == 1)).sum(0)
        fp = (pred & (yv == 0)).sum(0)
        fn = (~pred & (yv == 1)).sum(0)
        f1 = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
        macro = float(f1.mean())
        rec = {"epoch": ep + 1, "train_loss": float(np.mean(losses)), "val_macro_f1@0.5": round(macro, 4),
               "elapsed_s": round(time.time() - t0, 1)}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if macro > best_f1:
            best_f1 = macro
            torch.save(model.state_dict(), out_p / "best.pt")

    model.load_state_dict(torch.load(out_p / "best.pt", map_location="cpu"))
    probs, yv = evaluate_loader(model, dl_va, dev)
    thresholds = tune_thresholds(probs, yv) if tune else [0.5] * len(DEFECTS)
    cfg = {"arch": arch, "img_size": img_size, "pretrained": pretrained, "epochs": epochs, "batch_size": batch_size,
           "lr": lr, "aux_weight": aux_weight, "n_train": len(tr), "n_val": len(va), "seed": seed,
           "defects": list(DEFECTS), "thresholds": thresholds, "best_val_macro_f1@0.5": round(best_f1, 4),
           "train_time_s": round(time.time() - t0, 1), "history": history}
    (out_p / "config.json").write_text(json.dumps(cfg, indent=2))
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", choices=ARCHS, default="resnet18")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--pretrained", action="store_true", help="ImageNet init (downloads weights)")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tune", action="store_true", help="keep 0.5 thresholds instead of tuning on val")
    a = ap.parse_args(argv)
    cfg = train(a.data, a.out, a.arch, a.epochs, a.batch_size, a.lr, a.img_size, a.pretrained,
                num_workers=a.num_workers, max_train=a.max_train, seed=a.seed, threads=a.threads, tune=not a.no_tune)
    print(json.dumps({k: v for k, v in cfg.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
