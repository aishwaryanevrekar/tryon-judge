"""Compare judges against synthetic gold labels (and optionally human labels).

    python -m eval.evaluate --data data/synth --split test \
        --pred "CNN ResNet18=preds/cnn.jsonl" --price "CNN ResNet18=0.05" \
        --pred "Qwen3.5-2B zero-shot=preds/zeroshot.jsonl" --price "Qwen3.5-2B zero-shot=0.35" \
        --pred "TryOn-Judge (QLoRA)=preds/ft.jsonl" --price "TryOn-Judge (QLoRA)=0.35" \
        --human labels/human.csv --placeholder "Gemma 4 E2B zero-shot" --out reports/

``--price NAME=USD_PER_HOUR`` is the hardware price used for cost per 1000 judgements
(e.g. a CPU box ~$0.05/h, a cloud T4 ~$0.35/h — set your own). Writes report.md, metrics.json
and PNG plots to --out.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from baseline.data import load_split, read_jsonl
from core.schema import DEFECTS
from eval.human_labels import read_human_labels
from eval.metrics import cohens_kappa, cost_per_1000, judge_metrics

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def _kv(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items or []:
        k, _, v = it.rpartition("=")
        if not k:
            raise SystemExit(f"expected NAME=VALUE, got {it!r}")
        out[k] = v
    return out


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{nd}f}"


def breakdown(gold: list[dict], preds: dict, key) -> dict:
    groups: dict[str, list] = {}
    for g in gold:
        if g["id"] in preds:
            groups.setdefault(key(g), []).append(g)
    return {k: judge_metrics(v, preds) for k, v in sorted(groups.items())}


def severity_recall(gold, preds) -> dict:
    """Fail-detection recall per severity bin: do judges only catch the gross errors?"""
    out = {}
    for b in ("minor", "major"):
        gs = [g for g in gold if g.get("severity_bin") == b and g["id"] in preds]
        if gs:
            out[b] = {"n": len(gs), "recall": sum(preds[g["id"]]["parsed"]["verdict"] == "fail" for g in gs) / len(gs)}
    return out


def human_agreement(human: list[dict], gold_by_id: dict, systems: dict[str, dict]) -> dict:
    res = {}
    if any(h["id"] in gold_by_id for h in human):
        hs = [h for h in human if h["id"] in gold_by_id]
        res["synthetic labels"] = {"n": len(hs), "kappa": cohens_kappa([h["verdict"] for h in hs],
                                                                       [gold_by_id[h["id"]]["verdict"] for h in hs])}
    for name, preds in systems.items():
        hs = [h for h in human if h["id"] in preds]
        if not hs:
            continue
        m = judge_metrics(hs, preds)
        res[name] = {"n": len(hs), "kappa": m["verdict_kappa"], "verdict_accuracy": m["verdict_accuracy"],
                     "macro_f1": m["macro_f1"]}
    return res


def plots(results: dict, out: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return []
    names = list(results)
    files = []
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666"})
    # per-defect F1, grouped bars
    fig, ax = plt.subplots(figsize=(8, 3.8))
    k = len(names)
    width = 0.8 / max(1, k)
    for i, n in enumerate(names):
        vals = [results[n]["per_defect"][d]["f1"] for d in DEFECTS]
        xs = [j + (i - (k - 1) / 2) * width for j in range(len(DEFECTS))]
        ax.bar(xs, vals, width * 0.92, color=SERIES[i % len(SERIES)], label=n, edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(DEFECTS)), [d.replace("_", "\n") for d in DEFECTS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (test split)")
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    if k >= 2:
        ax.legend(frameon=False, ncols=min(k, 3), loc="upper center", bbox_to_anchor=(0.5, 1.15))
    else:
        ax.set_title(names[0], fontsize=10, color="#191919")
    fig.tight_layout()
    p = out / "f1_per_defect.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    files.append(p.name)
    # latency
    lat = [(n, results[n]["latency_mean_s"]) for n in names if not math.isnan(results[n]["latency_mean_s"])]
    if lat:
        fig, ax = plt.subplots(figsize=(6, 0.6 + 0.5 * len(lat)))
        ax.barh([n for n, _ in lat], [v * 1000 for _, v in lat], color=SERIES[0], height=0.5)
        for j, (_, v) in enumerate(lat):
            ax.text(v * 1000, j, f"  {v * 1000:.1f} ms", va="center", color="#191919", fontsize=9)
        ax.set_xscale("log")
        ax.set_xlabel("mean latency per image (ms, log scale)")
        ax.xaxis.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.invert_yaxis()
        fig.tight_layout()
        p = out / "latency.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        files.append(p.name)
    return files


def render_markdown(results, prices, placeholders, by_acc, sev, human, plot_files, title_note) -> str:
    L = [f"# TryOn-Judge evaluation report\n\n{title_note}\n"]
    L.append("## Overall\n")
    L.append("| System | n | Verdict acc | κ (verdict) | Macro-F1 (defects) | Exact match | JSON valid | JSON strict "
             "| Latency mean (ms) | p95 (ms) | $/1k judgements |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for n, m in results.items():
        c = cost_per_1000(m["latency_mean_s"], float(prices[n])) if n in prices else None
        L.append(f"| {n} | {m['n']} | {fmt(m['verdict_accuracy'])} | {fmt(m['verdict_kappa'])} | {fmt(m['macro_f1'])} | "
                 f"{fmt(m['exact_match'])} | {fmt(m['json_valid_rate'])} | {fmt(m['json_strict_rate'])} | "
                 f"{fmt(m['latency_mean_s'] * 1000, 1)} | {fmt(m['latency_p95_s'] * 1000, 1)} | "
                 f"{fmt(c['usd'], 4) if c else '–'} |")
    for p in placeholders:
        L.append(f"| {p} | TBD — run notebook | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |")
    L.append("\n## Per-defect precision / recall / F1\n")
    L.append("| System | " + " | ".join(DEFECTS) + " |")
    L.append("|---|" + "---|" * len(DEFECTS))
    for n, m in results.items():
        cells = [f"{fmt(m['per_defect'][d]['precision'], 2)} / {fmt(m['per_defect'][d]['recall'], 2)} / "
                 f"**{fmt(m['per_defect'][d]['f1'], 2)}** (n={m['per_defect'][d]['support']})" for d in DEFECTS]
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    loc = {n: m["localisation"] for n, m in results.items() if m.get("localisation")}
    if loc:
        L.append("\n## Localisation (gold fail frames with a box; missing box = IoU 0)\n")
        L.append("| System | n | Box given | Mean IoU | Mean IoU (when given) | IoU≥0.5 | Detect + localise |")
        L.append("|---|---|---|---|---|---|---|")
        for n, lm in loc.items():
            if n.startswith("Trivial"):
                continue
            L.append(f"| {n} | {lm['n']} | {fmt(lm['bbox_rate'])} | {fmt(lm['mean_iou'])} | "
                     f"{fmt(lm['mean_iou_when_given'])} | {fmt(lm['acc_iou50'])} | {fmt(lm['detect_and_localise'])} |")
        for p in placeholders:
            L.append(f"| {p} | TBD | TBD | TBD | TBD | TBD | TBD |")
        L.append("\n_Detect + localise = verdict \"fail\" **and** IoU ≥ 0.5 (SalArt-VQA-style chained scoring). "
                 "Judges that emit no boxes (CNN) score 0 here by construction._")
    L.append("\n## By accessory (verdict accuracy / macro-F1)\n")
    accs = sorted({a for n in by_acc for a in by_acc[n]})
    L.append("| System | " + " | ".join(accs) + " |")
    L.append("|---|" + "---|" * len(accs))
    for n in by_acc:
        L.append(f"| {n} | " + " | ".join(f"{fmt(by_acc[n][a]['verdict_accuracy'])} / {fmt(by_acc[n][a]['macro_f1'])}"
                                         if a in by_acc[n] else "–" for a in accs) + " |")
    L.append("\n## Fail recall by defect severity\n")
    L.append("| System | minor | major |\n|---|---|---|")
    for n in sev:
        L.append(f"| {n} | " + " | ".join(f"{fmt(sev[n][b]['recall'])} (n={sev[n][b]['n']})" if b in sev[n] else "–"
                                         for b in ("minor", "major")) + " |")
    if human:
        L.append("\n## Agreement with human labels\n")
        L.append("| Rater | n | Cohen's κ (verdict) | Verdict acc | Macro-F1 |\n|---|---|---|---|---|")
        for n, h in human.items():
            L.append(f"| {n} | {h['n']} | {fmt(h['kappa'])} | {fmt(h.get('verdict_accuracy'))} | {fmt(h.get('macro_f1'))} |")
    if plot_files:
        L.append("\n## Plots\n")
        L += [f"![{f}]({f})" for f in plot_files]
    L.append("\n_Unparsable outputs count as wrong verdicts and as 'no defects'. Cost = mean sequential latency × "
             "1000 × hardware $/h (prices: " + ", ".join(f"{k}=${v}/h" for k, v in prices.items()) + ")._\n")
    return "\n".join(L)


def trivial_systems(gold: list[dict]) -> dict[str, dict]:
    """Reference rows: what F1/accuracy a judge gets with no vision at all."""
    from core.schema import build_target, parse_judgement
    out = {}
    for name, defects in (("Trivial: always pass", []), ("Trivial: always fail (all defects)", list(DEFECTS))):
        raw = build_target(defects, "constant")
        parsed = parse_judgement(raw).to_dict()
        out[name] = {g["id"]: {"id": g["id"], "raw": raw, "latency_s": None, "parsed": parsed} for g in gold}
    return out


def evaluate(gold: list[dict], systems: dict[str, dict], prices: dict, out: Path, human_csv: str | None = None,
             placeholders=(), title_note: str = "", with_trivial: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if with_trivial:
        systems = {**systems, **trivial_systems(gold)}
    results = {n: judge_metrics(gold, p) for n, p in systems.items()}
    by_acc = {n: breakdown(gold, p, lambda g: g.get("accessory", "?")) for n, p in systems.items()}
    sev = {n: severity_recall(gold, p) for n, p in systems.items()}
    human = human_agreement(read_human_labels(human_csv), {g["id"]: g for g in gold}, systems) if human_csv else {}
    plot_files = plots({n: m for n, m in results.items() if not n.startswith("Trivial")}, out)
    md = render_markdown(results, prices, placeholders, by_acc, sev, human, plot_files, title_note)
    (out / "report.md").write_text(md)
    blob = {"results": results, "by_accessory": by_acc, "severity_recall": sev, "human": human, "prices": prices}
    (out / "metrics.json").write_text(json.dumps(blob, indent=2, default=float))
    return blob


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="synth dataset dir")
    ap.add_argument("--split", default="test")
    ap.add_argument("--gold-jsonl", help="alternatively: a gold JSONL with id/verdict/defects")
    ap.add_argument("--human", help="human labels CSV (also usable as gold with --gold-human)")
    ap.add_argument("--gold-human", action="store_true", help="use the human CSV as the gold set (real frames)")
    ap.add_argument("--pred", action="append", required=True, help="NAME=predictions.jsonl (repeatable)")
    ap.add_argument("--price", action="append", default=[], help="NAME=USD_PER_HOUR (repeatable)")
    ap.add_argument("--placeholder", action="append", default=[], help="add a TBD row for a system not yet run")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-trivial", action="store_true", help="omit always-pass / always-fail reference rows")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)
    if a.gold_human:
        gold = read_human_labels(a.human)
    elif a.gold_jsonl:
        gold = read_jsonl(a.gold_jsonl)
    else:
        gold = load_split(a.data, a.split)
    systems = {n: {r["id"]: r for r in read_jsonl(p)} for n, p in _kv(a.pred).items()}
    evaluate(gold, systems, _kv(a.price), Path(a.out), None if a.gold_human else a.human, a.placeholder, a.note,
             with_trivial=not a.no_trivial)
    print((Path(a.out) / "report.md").read_text())


if __name__ == "__main__":
    main()
