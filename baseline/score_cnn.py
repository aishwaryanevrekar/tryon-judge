"""Score a CNN run on a split, in batches (GPU when there is one). Same rows as ``eval.run_judge --backend cnn``.

    python -m baseline.score_cnn --cnn-run runs/cnn_224 --data data/all --split val --out preds/cnn_224_val.jsonl

``run_judge`` takes one image at a time, for latency; on a shared many-core host that crawled, hence this one.
"""
import argparse

from baseline.data import load_split, make_torch_dataset, write_jsonl
from eval.backends import CNNJudge


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("cnn-run", "data", "split", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--latency-n", type=int, default=30)
    a = ap.parse_args(argv)
    import torch

    judge = CNNJudge(a.cnn_run, threads=4)
    recs = load_split(a.data, a.split)
    lat = [judge.judge(r["_abs_image"]).latency_s for r in recs[: a.latency_n + 1]][1:]  # one at a time on the CPU, first left out
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = judge.model.to(dev)
    dl = torch.utils.data.DataLoader(make_torch_dataset(recs, judge.cfg["img_size"]), batch_size=a.batch_size, num_workers=a.num_workers)
    with torch.no_grad():
        P = [p for x, _, _ in dl for p in torch.sigmoid(model(x.to(dev))[0]).cpu().tolist()]
    rows = [{**judge.output(p, 0.0).to_row(r["id"]), "latency_s": lat[i] if i < len(lat) else None} for i, (r, p) in enumerate(zip(recs, P, strict=True))]
    write_jsonl(a.out, rows)
    print(a.cnn_run, a.split, len(rows), "verdict acc", sum(w["parsed"]["verdict"] == r["verdict"] for w, r in zip(rows, recs)) / len(rows), flush=True)


if __name__ == "__main__":
    main()
