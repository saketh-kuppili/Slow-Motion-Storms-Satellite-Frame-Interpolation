"""Week 4: the report's tables and figures, built only from results already saved by sms.evaluate and sms.train.

    python scripts/make_report.py                   # validation (development results)
    python scripts/make_report.py --split test      # after the Dec 9 freeze, once the test runs exist

Writes to reports/final/<split>/:
    results_table.md / .csv   every method, every metric (spec "Fixed numbers" order)
    per_event.md / .csv       the same per storm, so one odd storm cannot hide behind the mean
    failure_cases.csv         per method, the 5 windows with the largest min-temperature error (by rule)
    ci_table.md               key metrics with 95% block-bootstrap intervals
    paired_differences.md     A minus B on the same windows, with 95% intervals (ratios for edge sharpness)
    fig_per_k.png             min-temperature error and MAE against hidden frame k
    fig_cooling_curves.png    true vs predicted m(k) for the 3 windows with the fastest true cooling burst
    fig_training_tradeoff.png rapid-change MAE and min-temperature error against epoch (validation only)

Every selection here is a fixed rule (largest error, fastest burst), never a hand-picked example.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sms.config import reports_dir  # noqa: E402
from sms.evaluate import bootstrap_ci  # noqa: E402

ORDER = ["blend", "flow", "rife", "ft_l1", "ft_cold", "ft_l1_ref", "ft_cold_ref", "ft_tail", "ft_tail_ref",
         "fusion_ft_l1_ref", "fusion_ft_tail_ref", "ft_tail_ref_4f", "ft_tail_ref_ctx"]
# Scored once on the test storms (Phase 3, T3): every adopted method, both baselines, and the H2 pair.
FINAL_METHODS = ["blend", "flow", "rife", "ft_l1", "ft_cold", "ft_l1_ref", "ft_cold_ref", "ft_tail", "ft_tail_ref",
                 "fusion_ft_l1_ref", "ft_tail_ref_4f", "ft_tail_ref_ctx"]
NAMES = {"blend": "Linear blend", "flow": "Optical flow", "rife": "RIFE zero-shot",
         "ft_l1": "RIFE fine-tuned (L1)", "ft_cold": "RIFE fine-tuned (cold)",
         "ft_l1_ref": "Fine-tuned + refinement (L1)", "ft_cold_ref": "Fine-tuned + refinement (cold)",
         "ft_tail": "RIFE fine-tuned (cold-tail)", "ft_tail_ref": "Fine-tuned + refinement (cold-tail)",
         "fusion_ft_l1_ref": "Fusion: zero-shot core + refinement (L1)",
         "fusion_ft_tail_ref": "Fusion: zero-shot core + refinement (cold-tail)",
         "ft_tail_ref_4f": "Refinement (cold-tail) + neighbour frames",
         "ft_tail_ref_ctx": "Refinement (cold-tail), neighbour-frame windows"}
COLORS = {"blend": "#9a9a9a", "flow": "#6b4fbb", "rife": "#257de0", "ft_l1": "#f47230", "ft_cold": "#e0a800",
          "ft_l1_ref": "#00b894", "ft_cold_ref": "#ec4647", "ft_tail": "#8e1d1d", "ft_tail_ref": "#0e3d7e",
          "fusion_ft_l1_ref": "#9dc8f7", "fusion_ft_tail_ref": "#f5a3a3"}
TRAIN_RUNS = ["ft_l1", "ft_cold", "ft_l1_ref", "ft_cold_ref", "ft_tail", "ft_tail_ref"]
FIG_METHODS = ["blend", "flow", "rife", "ft_l1_ref"]  # fewer lines on the cooling figure, so it stays readable
COLUMNS = [  # (key, header, format) in the spec's order: image metrics, then idea 1, then idea 2
    ("rapid_mae", "Rapid MAE (K)", "{:.3f}"), ("mae", "MAE (K)", "{:.3f}"), ("psnr", "PSNR (dB)", "{:.2f}"),
    ("ssim", "SSIM", "{:.4f}"), ("td_error", "dT err (K/min)", "{:.3f}"),
    ("min_err", "Min-T err (K)", "{:+.3f}"), ("p01_err", "P1 err (K)", "{:+.3f}"),
    ("cold_area_ratio", "Cold area", "{:.3f}"), ("cold_iou", "Cold IoU", "{:.3f}"), ("edge_ratio", "Edge", "{:.3f}"),
    ("precision", "Top P", "{:.3f}"), ("recall", "Top R", "{:.3f}"), ("f1", "Top F1", "{:.3f}"),
    ("cooling_err", "Slope err (K/min)", "{:+.3f}"), ("curve_err", "Curve err (K)", "{:.3f}"),
    ("peak_cool_err", "Peak err (K/min)", "{:+.3f}")]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def methods_present(root: Path) -> list[str]:
    found = {p.parent.name for p in root.glob("*/summary.json")}
    return [m for m in ORDER if m in found] + sorted(found - set(ORDER))


def fmt(value, f) -> str:
    return "–" if value is None or value != value else f.format(value)


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def write_rows_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- tables
def results_table(root: Path, methods: list[str], out: Path) -> None:
    header = ["Method"] + [h for _, h, _ in COLUMNS]
    rows = []
    for m in methods:
        o = json.loads((root / m / "summary.json").read_text())["overall"]
        rows.append([NAMES.get(m, m)] + [fmt(o.get(k), f) for k, _, f in COLUMNS])
    (out / "results_table.md").write_text(markdown_table(header, rows), encoding="utf-8")
    write_rows_csv(out / "results_table.csv", header, rows)


def per_event_table(root: Path, methods: list[str], out: Path) -> None:
    header = ["Event", "Method", "Windows"] + [h for _, h, _ in COLUMNS]
    rows = []
    by_event = defaultdict(dict)
    for m in methods:
        for r in read_csv(root / m / "events.csv"):
            by_event[r["event_id"]][m] = r
    for e in sorted(by_event):
        for m in methods:
            r = by_event[e].get(m)
            if r:
                rows.append([e, NAMES.get(m, m), r["n_windows"]] + [fmt(num(r.get(k)), f) for k, _, f in COLUMNS])
    (out / "per_event.md").write_text(markdown_table(header, rows), encoding="utf-8")
    write_rows_csv(out / "per_event.csv", header, rows)


def failure_cases(root: Path, methods: list[str], out: Path, n: int = 5) -> None:
    """Per method: the n storm windows with the largest mean min-temperature error (cold-centred patches)."""
    header = ["method", "rank", "event_id", "window_id", "mean_min_err_K", "worst_frame_min_err_K",
              "missed_tops", "false_tops"]
    rows = []
    for m in methods:
        per_window = defaultdict(list)
        for f in read_csv(root / m / "frames.csv"):
            if f["kind"] == "cold_centred":
                per_window[(f["event_id"], f["window_id"])].append(f)
        scored = []
        for (e, w), fs in per_window.items():
            errs = [num(f["min_err"]) for f in fs if num(f["min_err"]) == num(f["min_err"])]
            if errs:
                scored.append((float(np.mean(errs)), max(errs), e, w, sum(int(num(f["fn"]) or 0) for f in fs),
                               sum(int(num(f["fp"]) or 0) for f in fs)))
        for rank, (mean_e, worst, e, w, fn, fp) in enumerate(sorted(scored, reverse=True)[:n], start=1):
            rows.append([m, rank, e, w, f"{mean_e:+.3f}", f"{worst:+.3f}", fn, fp])
    write_rows_csv(out / "failure_cases.csv", header, rows)


# ---------------------------------------------------------------- confidence intervals (block bootstrap)
CI_METRICS = [("rapid_mae", "Rapid MAE (K)", "mean", "{:.3f}"), ("mae", "MAE (K)", "mean", "{:.3f}"),
              ("min_err", "Min-T err (K)", "mean", "{:+.3f}"), ("cold_iou", "Cold IoU", "mean", "{:.3f}"),
              ("edge_ratio", "Edge", "log", "{:.3f}"),
              ("f1", "Top F1", "f1", "{:.3f}"), ("curve_err", "Curve err (K)", "mean", "{:.3f}"),
              ("peak_cool_err", "Peak err (K/min)", "mean", "{:+.3f}")]
PAIRS = [("flow", "blend"), ("rife", "flow"), ("ft_l1", "rife"), ("ft_cold", "ft_l1"), ("ft_l1_ref", "ft_l1"),
         ("ft_tail", "ft_l1"), ("ft_tail", "rife"), ("ft_tail_ref", "ft_l1_ref"), ("ft_tail_ref", "rife"),
         ("fusion_ft_l1_ref", "ft_l1_ref"), ("fusion_ft_l1_ref", "rife"),
         ("ft_tail_ref_4f", "ft_tail_ref_ctx")]  # H2: four frames vs two, both on windows with neighbour frames
BLOCK = 12  # 1 hour of windows: 12 on GOES (a window every 5 min), 6 on Himawari (every 10 min); set in main()
PAIR_KEYS = ["rapid_mae", "min_err", "cold_iou", "edge_ratio", "f1"]


def f1_of(x: np.ndarray) -> float:
    tp, fp, fn = x.sum(axis=0)
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else math.nan


STAT = {"mean": lambda x: float(np.nanmean(x[:, 0])), "log": lambda x: float(np.nanmean(x[:, 0])), "f1": f1_of}


def window_records(root: Path, m: str) -> dict:
    """metric -> event -> {window_id: row}: frame means per window (log2 for ratios), summed top counts for F1."""
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for f in read_csv(root / m / "frames.csv"):
        e, w = f["event_id"], f["window_id"]
        for key in ("rapid_mae", "mae"):
            acc[key][e][w].append(num(f[key]))
        if f["kind"] == "cold_centred":
            acc["min_err"][e][w].append(num(f["min_err"]))
            acc["cold_iou"][e][w].append(num(f.get("cold_iou")))
            if num(f["edge_ratio"]) == num(f["edge_ratio"]):
                acc["edge_ratio"][e][w].append(math.log2(max(num(f["edge_ratio"]), 1e-3)))
            acc["f1"][e][w].append([num(f[k]) for k in ("tp", "fp", "fn")])
    for q in read_csv(root / m / "patches.csv"):
        if q["kind"] == "cold_centred":
            for key in ("curve_err", "peak_cool_err"):
                acc[key][q["event_id"]][q["window_id"]].append(num(q[key]))
    kinds = {k: kind for k, _, kind, _ in CI_METRICS}
    return {key: {e: {w: (np.sum(v, axis=0) if kinds[key] == "f1" else [np.nanmean(v)]) for w, v in ws.items()}
                  for e, ws in evs.items()} for key, evs in acc.items()}


def as_arrays(recs: dict) -> dict:
    return {e: np.array([recs[e][w] for w in sorted(recs[e])], dtype=float) for e in recs}


def ci_tables(root: Path, methods: list[str], out: Path) -> None:
    recs = {m: window_records(root, m) for m in methods}
    rows = []
    for m in methods:
        cells = []
        for key, _, kind, f in CI_METRICS:
            pt, lo, hi = bootstrap_ci(as_arrays(recs[m][key]), STAT[kind], block=BLOCK)
            pt, lo, hi = (2 ** v for v in (pt, lo, hi)) if kind == "log" else (pt, lo, hi)
            cells.append(f"{f.format(pt)} [{f.format(lo)}, {f.format(hi)}]")
        rows.append([NAMES.get(m, m)] + cells)
    (out / "ci_table.md").write_text(markdown_table(["Method"] + [h for _, h, _, _ in CI_METRICS], rows), "utf-8")

    rows = []
    for a, b in [(a, b) for a, b in PAIRS if a in recs and b in recs]:
        for key in PAIR_KEYS:
            kind = next(k for kk, _, k, _ in CI_METRICS if kk == key)
            ra, rb = recs[a][key], recs[b][key]
            joint = {e: np.array([np.r_[ra[e][w], rb[e][w]] for w in sorted(set(ra[e]) & set(rb[e]))])
                     for e in ra if e in rb}
            d = len(next(iter(joint.values()))[0]) // 2
            pt, lo, hi = bootstrap_ci(joint, lambda x, k=kind: STAT[k](x[:, :d]) - STAT[k](x[:, d:]), block=BLOCK)
            label = "ratio" if kind == "log" else "difference"
            pt, lo, hi = (2 ** v for v in (pt, lo, hi)) if kind == "log" else (pt, lo, hi)
            null = 1.0 if kind == "log" else 0.0
            rows.append([f"{NAMES.get(a, a)} vs {NAMES.get(b, b)}", key, label, f"{pt:+.3f}" if kind != "log" else f"{pt:.3f}",
                         f"[{lo:.3f}, {hi:.3f}]", "yes" if lo > null or hi < null else "no"])
    header = ["Comparison (A vs B)", "Metric", "A vs B as", "Estimate", "95% CI", "Real difference?"]
    (out / "paired_differences.md").write_text(markdown_table(header, rows), "utf-8")


# ---------------------------------------------------------------- figures
def _style():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def fig_per_k(root: Path, methods: list[str], out: Path) -> None:
    _style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    for m in methods:
        rows = read_csv(root / m / "per_k.csv")
        k = [int(r["k"]) for r in rows]
        a1.plot(k, [num(r["min_err"]) for r in rows], marker="o", ms=3, color=COLORS.get(m), label=NAMES.get(m, m))
        a2.plot(k, [num(r["mae"]) for r in rows], marker="o", ms=3, color=COLORS.get(m))
    a1.axhline(0, color="#666", lw=0.8, ls="--")
    a1.set(xlabel="hidden frame k (minutes after I0)", ylabel="min-temperature error (K)",
           title="Core warming by frame (positive = too warm)")
    a2.set(xlabel="hidden frame k (minutes after I0)", ylabel="MAE (K)", title="Average error by frame")
    for a in (a1, a2):
        a.set_xticks(range(1, 10))
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.12))
    fig.savefig(out / "fig_per_k.png")
    plt.close(fig)


def fig_cooling_curves(root: Path, methods: list[str], out: Path, n: int = 3) -> None:
    """The n windows with the fastest true one-minute cooling burst (most negative peak_cool_true)."""
    _style()
    shown = [m for m in FIG_METHODS if m in methods]
    if not shown:
        return
    patches = {m: {r["window_id"]: r for r in read_csv(root / m / "patches.csv") if r["kind"] == "cold_centred"}
               for m in shown}
    ref = patches[shown[0]]
    windows = sorted((w for w in ref if num(ref[w]["peak_cool_true"]) == num(ref[w]["peak_cool_true"])),
                     key=lambda w: num(ref[w]["peak_cool_true"]))[:n]
    if not windows:
        return
    fig, axes = plt.subplots(1, len(windows), figsize=(3.4 * len(windows), 3.0), squeeze=False)
    for ax, w in zip(axes[0], windows):
        m_true = [num(x) for x in ref[w]["m_true"].split(";")]
        ax.plot(range(len(m_true)), m_true, color="black", lw=2.2, marker="o", ms=3, label="Truth")
        for m in shown:
            if w in patches[m]:
                ax.plot(range(len(m_true)), [num(x) for x in patches[m][w]["m_pred"].split(";")],
                        color=COLORS.get(m), lw=1.3, label=NAMES.get(m, m))
        ax.set(title=f"{w} (fastest burst {num(ref[w]['peak_cool_true']):+.1f} K/min)", xlabel="minute",
               ylabel="coldest temperature in storm (K)")
        ax.title.set_fontsize(7)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=7,
               bbox_to_anchor=(0.5, -0.1))
    fig.savefig(out / "fig_cooling_curves.png")
    plt.close(fig)


def fig_core_error(root: Path, methods: list[str], out: Path) -> None:
    """Coldest-spot error against rapid-change MAE, each with its 95% block-bootstrap interval."""
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in [m for m in methods if m in FINAL_METHODS] or methods:
        recs = window_records(root, m)
        x, xlo, xhi = bootstrap_ci(as_arrays(recs["rapid_mae"]), STAT["mean"], n_boot=300, block=BLOCK)
        y, ylo, yhi = bootstrap_ci(as_arrays(recs["min_err"]), STAT["mean"], n_boot=300, block=BLOCK)
        ax.errorbar(x, y, xerr=[[max(x - xlo, 0)], [max(xhi - x, 0)]], yerr=[[max(y - ylo, 0)], [max(yhi - y, 0)]],
                    fmt="o", ms=5, capsize=2,
                    color=COLORS.get(m, "#333333"), label=NAMES.get(m, m))
    ax.axhline(0, color="#666", lw=0.8, ls="--")
    ax.set(xlabel="rapid-change MAE (K), lower is better", ylabel="coldest-spot error (K), 0 is best",
           title="Pixel accuracy vs storm-core accuracy (95% CIs)")
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.savefig(out / "fig_core_error.png")
    plt.close(fig)


def fig_blend_diagnostic(out: Path) -> None:
    """Coldest-spot error of each warped frame, their colder value and RIFE's blend (from diagnose_blend.py)."""
    files = {m: out / f"blend_diagnostic_{m}.csv" for m in ("rife", "ft_l1")}
    files = {m: f for m, f in files.items() if f.exists()}
    if not files:
        return
    _style()
    parts = [("min_err_I0w", "warped I0"), ("min_err_I1w", "warped I1"), ("min_err_colder", "colder of the two"),
             ("min_err_blend", "RIFE blend")]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for j, (m, f) in enumerate(files.items()):
        rows = read_csv(f)
        vals = [float(np.nanmean([num(r[k]) for r in rows])) for k, _ in parts]
        ax.bar(np.arange(len(parts)) + (j - 0.5) * 0.38, vals, width=0.36, color=COLORS.get(m), label=NAMES.get(m, m))
    ax.axhline(0, color="#666", lw=0.8)
    ax.set_xticks(range(len(parts)), [h for _, h in parts])
    ax.set(ylabel="coldest-spot error (K)", title="The warming comes from the blend, not the warping")
    ax.legend(fontsize=7)
    fig.savefig(out / "fig_blend_diagnostic.png")
    plt.close(fig)


def fig_training_tradeoff(out: Path) -> None:
    _style()
    logs = {r: reports_dir() / "train" / r / "log.csv" for r in TRAIN_RUNS}
    logs = {r: p for r, p in logs.items() if p.exists()}
    if not logs:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    for r, p in logs.items():
        rows = [x for x in read_csv(p) if x.get("rapid_mae")]
        ep = [int(x["epoch"]) for x in rows]
        a1.plot(ep, [num(x["rapid_mae"]) for x in rows], marker="o", ms=3, color=COLORS.get(r), label=NAMES.get(r, r))
        a2.plot(ep, [num(x["min_err"]) for x in rows], marker="o", ms=3, color=COLORS.get(r))
    a1.set(xlabel="epoch (0 = starting point)", ylabel="rapid-change MAE (K)", title="Average error falls ...")
    a2.set(xlabel="epoch (0 = starting point)", ylabel="min-temperature error (K)", title="... while the core warms")
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.1))
    fig.savefig(out / "fig_training_tradeoff.png")
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="validation", choices=["train", "validation", "test", "himawari"])
    args = p.parse_args(argv)
    global BLOCK
    BLOCK = 6 if args.split == "himawari" else 12
    root = reports_dir() / "eval" / args.split
    methods = methods_present(root)
    if not methods:
        raise SystemExit(f"no results under {root}; run `python -m sms.evaluate run ...` first")
    out = reports_dir() / "final" / args.split
    out.mkdir(parents=True, exist_ok=True)
    results_table(root, methods, out)
    per_event_table(root, methods, out)
    failure_cases(root, methods, out)
    ci_tables(root, methods, out)
    fig_core_error(root, methods, out)
    fig_blend_diagnostic(out)
    fig_per_k(root, methods, out)
    fig_cooling_curves(root, methods, out)
    if args.split == "validation":  # training curves are validation scores; never shown for test
        fig_training_tradeoff(out)
    print(f"{len(methods)} methods ({', '.join(methods)}) -> {out}")
    for f in sorted(out.iterdir()):
        print("  ", f.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
