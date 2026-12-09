"""Phase 5 evaluation: score any interpolation method on a split, following the metric spec.

    python -m sms.evaluate run --method blend --split validation
    python -m sms.evaluate run --method flow  --split validation
    python -m sms.evaluate run --method rife  --split validation --rife-dir ../Practical-RIFE --device mps
    python -m sms.evaluate run --method ckpt  --checkpoint runs/ft_cold/best.pt   # a trained model
    python -m sms.evaluate table --split validation          # compare every method run so far

A method is any function predict(I0_K, I1_K, t) -> (len(t), H, W) kelvin, so a training script can score a
checkpoint with evaluate_split(predict, "validation") (week 3). Results go to reports/eval/<split>/<method>/.

Averaging (spec "How results are combined"): frames -> patch -> window -> event -> mean over events, so every
storm counts equally. Ratios use geometric means; top counts are pooled within an event before P/R/F1.
Image metrics use every patch; storm metrics use only cold_centred patches.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import metrics as M
from .acquire import write_csv
from .config import reports_dir
from .dataset import load_index, read_sample

IMAGE_KEYS = ["mae", "rmse", "psnr", "ssim", "rapid_mae"]
STORM_KEYS = ["min_err", "p01_err", "cold_iou"]
RATIO_KEYS = ["cold_area_ratio", "edge_ratio"]
COUNT_KEYS = ["tp", "fp", "fn"]
WINDOW_KEYS = ["td_error"]
COOLING_KEYS = ["cooling_true", "cooling_pred", "cooling_err", "cooling_abs_err", "curve_err",
                "peak_cool_true", "peak_cool_err", "peak_cool_abs_err"]
FRAME_FIELDS = ["event_id", "window_id", "patch_id", "kind", "k", "t", *IMAGE_KEYS, *STORM_KEYS, *RATIO_KEYS,
                "n_true_tops", "n_pred_tops", *COUNT_KEYS]
PATCH_FIELDS = ["event_id", "window_id", "patch_id", "kind", *WINDOW_KEYS, *COOLING_KEYS, "m_true", "m_pred"]
TABLE_COLUMNS = [  # (summary key, header, format)
    ("rapid_mae", "rapid MAE K", "{:.3f}"), ("mae", "MAE K", "{:.3f}"), ("psnr", "PSNR", "{:.2f}"),
    ("ssim", "SSIM", "{:.4f}"), ("td_error", "dT err K/min", "{:.3f}"), ("min_err", "min err K", "{:+.3f}"),
    ("p01_err", "p01 err K", "{:+.3f}"), ("cold_area_ratio", "cold area", "{:.3f}"), ("cold_iou", "cold IoU", "{:.3f}"),
    ("edge_ratio", "edge", "{:.3f}"), ("f1", "top F1", "{:.3f}"), ("cooling_err", "cool err K/min", "{:+.3f}"),
    ("curve_err", "curve err K", "{:.3f}"), ("peak_cool_err", "peak err K/min", "{:+.3f}")]


# ---------------------------------------------------------------- methods
def get_method(name: str, rife_dir: str | None = None, device: str | None = None, checkpoint: str | None = None,
               tau: float | None = None):
    from . import baselines

    if name == "blend":
        return baselines.linear_blend
    if name == "flow":
        return baselines.optical_flow_interp
    if name == "rife":
        from .rife import load_rife, rife_interp

        if not rife_dir:
            raise SystemExit("--rife-dir is required for the rife method (see sms/rife.py)")
        model = load_rife(rife_dir, device)
        return lambda I0, I1, t: rife_interp(model, I0, I1, t)
    if name == "ckpt":
        from .train import load_checkpoint, make_predict, pick_device

        if not checkpoint:
            raise SystemExit("--checkpoint is required for the ckpt method (a runs/<run>/best.pt)")
        dev = pick_device(device)
        return make_predict(load_checkpoint(checkpoint, rife_dir, dev), dev)
    if name == "fusion":  # zero-shot RIFE inside the input-defined core, a trained model elsewhere
        if not checkpoint:
            raise SystemExit("--checkpoint is required for the fusion method (the model used outside the core)")
        core, outer = get_method("rife", rife_dir, device), get_method("ckpt", rife_dir, device, checkpoint)
        return lambda I0, I1, t: baselines.fuse(core(I0, I1, t), outer(I0, I1, t), baselines.core_mask(I0, I1))
    if name == "coldwins":  # zero-shot RIFE, or a fine-tuned RIFE checkpoint, with the cold-wins blend mask
        from .rife import coldwins_interp, load_rife

        if tau is None:
            raise SystemExit("--tau (kelvin) is required for the coldwins method")
        if checkpoint:
            from .train import load_checkpoint, pick_device

            net = load_checkpoint(checkpoint, rife_dir, pick_device(device))
            if net.kind != "rife":
                raise SystemExit("coldwins needs a RIFE checkpoint (ft_l1, ft_tail ...), not a refinement one")
            model = net._rife
        else:
            model = load_rife(rife_dir, device)
        return lambda I0, I1, t: coldwins_interp(model, I0, I1, t, tau)
    raise SystemExit(f"unknown method {name!r}; choose blend, flow, rife, ckpt, fusion or coldwins")


# ---------------------------------------------------------------- one patch of one window
def evaluate_patch(true_seq_K: np.ndarray, valid_seq: np.ndarray, pred_hidden_K: np.ndarray,
                   t: np.ndarray, span_s: float, storm: bool) -> tuple[list[dict], dict]:
    """Frame rows (k = 1..n-1) and one patch row for a window cropped to one patch."""
    n = true_seq_K.shape[0] - 1
    if pred_hidden_K.shape != true_seq_K[1:n].shape:
        raise ValueError(f"prediction shape {pred_hidden_K.shape}, expected {true_seq_K[1:n].shape}")
    pred_seq = np.concatenate([true_seq_K[:1], pred_hidden_K.astype(np.float64), true_seq_K[n:]], axis=0)
    times_min = t * span_s / 60.0
    rapid = M.rapid_change_mask(true_seq_K, valid_seq)
    regions = [M.storm_region(true_seq_K[k], valid_seq[k]) for k in range(n + 1)] if storm else None

    frames = []
    for k in range(1, n):
        p, q, v = pred_seq[k], true_seq_K[k], valid_seq[k]
        row = {"k": k, "t": float(t[k]), **M.image_metrics(p, q, v), "rapid_mae": M.rapid_change_mae(p, q, rapid)}
        if storm:
            cc = M.cold_core_metrics(p, q, v, region=regions[k])
            true_tops, pred_tops = M.detect_tops(q, v), M.detect_tops(p, v)
            row |= {key: cc[key] for key in STORM_KEYS + RATIO_KEYS}
            row |= {"n_true_tops": len(true_tops), "n_pred_tops": len(pred_tops), **M.match_tops(pred_tops, true_tops)}
        frames.append(row)

    patch = {"td_error": M.temporal_difference_error(pred_seq, true_seq_K, valid_seq, times_min)}
    if storm:
        c = M.cooling_rate_error(pred_seq, true_seq_K, regions, times_min)
        patch |= {key: c[key] for key in ("cooling_true", "cooling_pred", "cooling_err", "curve_err",
                                          "peak_cool_true", "peak_cool_err")}
        patch |= {"cooling_abs_err": abs(c["cooling_err"]), "peak_cool_abs_err": abs(c["peak_cool_err"]),
                  "m_true": ";".join(f"{x:.3f}" for x in c["m_true"]),
                  "m_pred": ";".join(f"{x:.3f}" for x in c["m_pred"])}
    return frames, patch


# ---------------------------------------------------------------- aggregation
def _mean(values) -> float:
    v = [x for x in values if x is not None and x == x and not (isinstance(x, float) and math.isinf(x))]
    return float(np.mean(v)) if v else math.nan


def _patch_level(frames: list[dict], patches: list[dict]) -> dict[str, dict]:
    """Per patch: frame means (image + storm), geometric-mean ratios, summed top counts, plus the patch row."""
    by_patch = defaultdict(list)
    for f in frames:
        by_patch[f["patch_id"]].append(f)
    out = {}
    for p in patches:
        fs = by_patch[p["patch_id"]]
        row = {"event_id": p["event_id"], "window_id": p["window_id"], "kind": p["kind"]}
        row |= {k: _mean(f.get(k) for f in fs) for k in IMAGE_KEYS + STORM_KEYS}
        row |= {k: M.geometric_mean([f.get(k, math.nan) for f in fs]) for k in RATIO_KEYS}
        row |= {k: sum(f.get(k, 0) or 0 for f in fs) for k in COUNT_KEYS}
        row |= {k: p.get(k, math.nan) for k in WINDOW_KEYS + COOLING_KEYS}
        out[p["patch_id"]] = row
    return out


def _group_mean(rows: list[dict], key_field: str, keys_mean, keys_ratio, keys_sum) -> dict[str, dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[r[key_field]].append(r)
    out = {}
    for g, rs in groups.items():
        row = {"event_id": rs[0]["event_id"], "n": len(rs)}
        row |= {k: _mean(r.get(k) for r in rs) for k in keys_mean}
        row |= {k: M.geometric_mean([r.get(k, math.nan) for r in rs]) for k in keys_ratio}
        row |= {k: sum(r.get(k, 0) or 0 for r in rs) for k in keys_sum}
        out[g] = row
    return out


def aggregate(frames: list[dict], patches: list[dict]) -> dict:
    """Patch -> window -> event -> overall (mean over events), plus the per-k curve."""
    patch_rows = list(_patch_level(frames, patches).values())
    image_rows = patch_rows
    storm_rows = [r for r in patch_rows if r["kind"] == "cold_centred"]
    mean_img, mean_storm = IMAGE_KEYS + WINDOW_KEYS, STORM_KEYS + COOLING_KEYS

    win_img = _group_mean(image_rows, "window_id", mean_img, [], [])
    win_storm = _group_mean(storm_rows, "window_id", mean_storm, RATIO_KEYS, COUNT_KEYS)
    ev_img = _group_mean(list(win_img.values()), "event_id", mean_img, [], [])
    ev_storm = _group_mean(list(win_storm.values()), "event_id", mean_storm, RATIO_KEYS, COUNT_KEYS)

    events = {}
    for e in sorted(set(ev_img) | set(ev_storm)):
        row = {"event_id": e, "n_windows": ev_img.get(e, {}).get("n", 0),
               "n_storm_windows": ev_storm.get(e, {}).get("n", 0)}
        row |= {k: ev_img.get(e, {}).get(k, math.nan) for k in mean_img}
        row |= {k: ev_storm.get(e, {}).get(k, math.nan) for k in mean_storm + RATIO_KEYS}
        counts = {k: ev_storm.get(e, {}).get(k, 0) for k in COUNT_KEYS}
        row |= counts | M.precision_recall_f1(counts["tp"], counts["fp"], counts["fn"])
        events[e] = row

    ev_list = list(events.values())
    overall = {k: _mean(r[k] for r in ev_list)
               for k in mean_img + mean_storm + ["precision", "recall", "f1"]}
    overall |= {k: M.geometric_mean([r[k] for r in ev_list]) for k in RATIO_KEYS}
    overall |= {"n_events": len(ev_list), "n_windows": sum(r["n_windows"] for r in ev_list),
                "n_storm_windows": sum(r["n_storm_windows"] for r in ev_list)}

    per_k = []
    for k in sorted({f["k"] for f in frames}):
        fk = [f for f in frames if f["k"] == k]
        by_event = defaultdict(list)
        for f in fk:
            by_event[f["event_id"]].append(f)
        row = {"k": k}
        for key in IMAGE_KEYS + STORM_KEYS:
            row[key] = _mean(_mean(f.get(key) for f in fs) for fs in by_event.values())
        per_k.append(row)
    return {"overall": overall, "events": ev_list, "per_k": per_k}


# ---------------------------------------------------------------- confidence intervals
BLOCK_WINDOWS = 12   # 1 hour of window starts (every 5 min); neighbouring windows share frames
N_BOOT = 1000


def block_resample(n: int, rng: np.random.Generator, block: int = BLOCK_WINDOWS) -> np.ndarray:
    """Indices 0..n-1 resampled as contiguous blocks (moving-block bootstrap), n of them."""
    block = min(block, n)
    starts = rng.integers(0, n - block + 1, size=-(-n // block))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def bootstrap_ci(per_event: dict, stat, n_boot: int = N_BOOT, seed: int = 0,
                 block: int = BLOCK_WINDOWS) -> tuple[float, float, float]:
    """Point estimate and 95% interval of the mean over events of stat(event's window records).

    per_event maps an event to its window records in time order (an array, one row per window); blocks
    are resampled within each event, so every storm still counts once.
    """
    rng = np.random.default_rng(seed)
    point = float(np.mean([stat(r) for r in per_event.values()]))
    boots = [np.mean([stat(r[block_resample(len(r), rng, block)]) for r in per_event.values()]) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


# ---------------------------------------------------------------- a whole split
def evaluate_split(predict, split: str = "validation", *, events=None, limit: int | None = None,
                   progress: bool = True, context_only: bool = False) -> dict:
    """Run predict on every (window, patch) of a split and score it; returns rows and the aggregate."""
    windows, patches = load_index(split)
    by_id = {w["window_id"]: w for w in windows}
    items = [(by_id[p["window_id"]], p) for p in patches
             if p["window_id"] in by_id and (events is None or p["event_id"] in events)]
    if limit:
        items = items[:limit]
    needs_context = getattr(predict, "needs_context", False)
    if needs_context or context_only:  # only windows with both neighbour frames (spec: same subset for all methods)
        from .torch_data import has_context

        items = [(w, p) for w, p in items if has_context(w)]
    if not items:
        raise ValueError(f"no patches for split {split!r}")
    frames, patch_rows, t0 = [], [], time.time()
    for i, (w, p) in enumerate(items):
        s = read_sample(w, p)
        bt, valid, t = s["core_bt_K"].astype(np.float64), s["core_valid"], s["t_fractions"]
        ctx = (s["ctx_before_bt_K"], s["ctx_after_bt_K"]) if needs_context else ()
        pred = np.asarray(predict(bt[0], bt[-1], t[1:-1], *ctx))
        storm = p["kind"] == "cold_centred"
        fr, pr = evaluate_patch(bt, valid, pred, t, float(w["span_s"]), storm)
        ids = {"event_id": w["event_id"], "window_id": w["window_id"], "patch_id": p["patch_id"], "kind": p["kind"]}
        frames += [ids | r for r in fr]
        patch_rows.append(ids | pr)
        if progress and (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(items)} patches, {time.time() - t0:.0f} s")
    result = aggregate(frames, patch_rows)
    n_windows = len({w["window_id"] for w, _ in items})
    n_storm = len({w["window_id"] for w, p in items if p["kind"] == "cold_centred"})
    result["coverage"] = {"n_patches": len(items), "n_windows": n_windows, "n_windows_with_cold_centred": n_storm}
    result["frames"], result["patches"] = frames, patch_rows
    return result


def _fmt(row: dict) -> dict:
    return {k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()}


def save_result(result: dict, split: str, method: str) -> Path:
    out = reports_dir() / "eval" / split / method
    write_csv(out / "frames.csv", FRAME_FIELDS, [_fmt({k: f.get(k, "") for k in FRAME_FIELDS}) for f in result["frames"]])
    write_csv(out / "patches.csv", PATCH_FIELDS, [_fmt({k: p.get(k, "") for k in PATCH_FIELDS}) for p in result["patches"]])
    ev_fields = list(result["events"][0].keys())
    write_csv(out / "events.csv", ev_fields, [_fmt(r) for r in result["events"]])
    write_csv(out / "per_k.csv", list(result["per_k"][0].keys()), [_fmt(r) for r in result["per_k"]])
    summary = {"method": method, "split": split, "overall": result["overall"], "coverage": result["coverage"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    return out


def print_table(split: str) -> None:
    root = reports_dir() / "eval" / split
    rows = [json.loads(p.read_text()) for p in sorted(root.glob("*/summary.json"))]
    if not rows:
        raise SystemExit(f"no results under {root}; run `python -m sms.evaluate run ...` first")
    head = f"{'method':10}" + "".join(f"{h:>15}" for _, h, _ in TABLE_COLUMNS)
    print(head)
    print("-" * len(head))
    for r in rows:
        o = r["overall"]
        cells = "".join(f"{(fmt.format(o[k]) if o.get(k) == o.get(k) else 'nan'):>15}" for k, _, fmt in TABLE_COLUMNS)
        print(f"{r['method']:10}{cells}")
    c = rows[0]["coverage"]
    print(f"\n{rows[0]['overall']['n_events']} events, {c['n_windows']} windows, {c['n_patches']} patches; "
          f"{c['n_windows_with_cold_centred']} windows have a cold-centred patch")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--method", required=True, choices=["blend", "flow", "rife", "ckpt", "fusion", "coldwins"])
    run.add_argument("--tau", type=float, help="for coldwins: temperature scale in K")
    run.add_argument("--context-only", action="store_true", help="score only windows with both neighbour frames")
    run.add_argument("--checkpoint", help="for ckpt: a trained runs/<run>/best.pt")
    run.add_argument("--name", help="results folder name (default: the method, or the run for ckpt)")
    run.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    run.add_argument("--events", nargs="+")
    run.add_argument("--limit", type=int, help="score only the first N patches (quick checks)")
    run.add_argument("--rife-dir")
    run.add_argument("--device", help='for rife: "mps" (Apple GPU), "cuda" or "cpu"; default is RIFE\'s own choice')
    tab = sub.add_parser("table")
    tab.add_argument("--split", default="validation")
    args = p.parse_args(argv)

    if args.command == "table":
        print_table(args.split)
        return 0
    if args.method in ("rife", "ckpt", "fusion", "coldwins") and not args.rife_dir:
        args.rife_dir = str(Path(__file__).resolve().parents[2].parent / "Practical-RIFE")
    predict = get_method(args.method, args.rife_dir, args.device, args.checkpoint, args.tau)
    run_name = Path(args.checkpoint).parent.name if args.checkpoint else None
    names = {"ckpt": run_name, "fusion": f"fusion_{run_name}",
             "coldwins": f"coldwins_{run_name or 'rife'}_tau{args.tau:g}" if args.tau else None}
    name = (args.name or names.get(args.method) or args.method) + ("_ctx" if args.context_only else "")
    t0 = time.time()
    result = evaluate_split(predict, args.split, events=args.events, limit=args.limit, context_only=args.context_only)
    out = save_result(result, args.split, name)
    o, c = result["overall"], result["coverage"]
    print(f"\n{name} on {args.split}: {c['n_patches']} patches in {time.time() - t0:.0f} s -> {out}")
    print(f"  windows with a cold-centred patch: {c['n_windows_with_cold_centred']} of {c['n_windows']}")
    for k, h, fmt in TABLE_COLUMNS:
        print(f"  {h:15} {fmt.format(o[k]) if o.get(k) == o.get(k) else 'nan'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
