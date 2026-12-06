"""Run the overshooting-top detector and the cooling-rate code on REAL frames only (week 2 check).

Before any model is scored, the science metrics must behave sensibly on the truth: tops should show
up in strong storms, and the minimum-temperature curves should look like real storm evolution.
Uses cold_centred patches of the validation split (never test) and writes:

    reports/science_check/tops_per_event.csv     tops per hidden frame, per event
    reports/science_check/cooling_per_event.csv  true cooling slopes, per event
    reports/science_check/tops_example.png       the frame with the most tops, centers circled
    reports/science_check/cooling_curves.png     m(k) for the three fastest-cooling windows

    python scripts/check_science_metrics.py
    python scripts/check_science_metrics.py --split train --limit 200
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sms import metrics as M  # noqa: E402
from sms.acquire import write_csv  # noqa: E402
from sms.config import reports_dir  # noqa: E402
from sms.dataset import load_index, read_sample  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="validation", choices=["train", "validation"])
    p.add_argument("--limit", type=int, help="only the first N cold-centred patches")
    args = p.parse_args(argv)

    windows, patches = load_index(args.split)
    by_id = {w["window_id"]: w for w in windows}
    items = [(by_id[q["window_id"]], q) for q in patches if q["kind"] == "cold_centred" and q["window_id"] in by_id]
    if args.limit:
        items = items[:args.limit]
    print(f"{len(items)} cold-centred patches in {args.split} ({len(windows)} windows)")

    tops = defaultdict(list)       # event -> tops per hidden frame
    contrast = defaultdict(list)   # event -> anvil minus top temperature (K)
    slopes = defaultdict(list)     # event -> true cooling slope (K/min)
    best_frame, curves = None, []
    for i, (w, q) in enumerate(items):
        s = read_sample(w, q)
        bt, valid, t = s["core_bt_K"].astype(np.float64), s["core_valid"], s["t_fractions"]
        n = bt.shape[0] - 1
        for k in range(1, n):
            found = M.detect_tops(bt[k], valid[k])
            tops[w["event_id"]].append(len(found))
            contrast[w["event_id"]] += [x["anvil_K"] - x["bt_K"] for x in found]
            if best_frame is None or len(found) > len(best_frame[2]):
                best_frame = (bt[k], f"{w['window_id']} k={k}", found)
        regions = [M.storm_region(bt[k], valid[k]) for k in range(n + 1)]
        times_min = t * float(w["span_s"]) / 60.0
        m = M.min_temperature_curve(bt, regions)
        slope = M.cooling_slope(m, times_min)
        slopes[w["event_id"]].append(slope)
        curves.append((slope, times_min, m, w["window_id"]))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(items)}")

    out = reports_dir() / "science_check"
    top_rows, cool_rows = [], []
    print(f"\n{'event':6} {'frames':>6} {'tops/frame':>10} {'frames w/ top':>13} {'median contrast K':>17}")
    for e in sorted(tops):
        x = np.array(tops[e])
        row = {"event_id": e, "n_frames": len(x), "mean_tops_per_frame": f"{x.mean():.3f}",
               "fraction_frames_with_top": f"{(x > 0).mean():.3f}",
               "median_contrast_K": f"{np.median(contrast[e]):.2f}" if contrast[e] else ""}
        top_rows.append(row)
        print(f"{e:6} {len(x):6d} {x.mean():10.2f} {100 * (x > 0).mean():12.0f}% {row['median_contrast_K']:>17}")
    print(f"\n{'event':6} {'windows':>7} {'median slope K/min':>18} {'cooling %':>9}")
    for e in sorted(slopes):
        x = np.array([v for v in slopes[e] if v == v])
        cool_rows.append({"event_id": e, "n_windows": len(x), "median_slope_K_per_min": f"{np.median(x):.3f}",
                          "p10": f"{np.percentile(x, 10):.3f}", "p90": f"{np.percentile(x, 90):.3f}",
                          "fraction_cooling": f"{(x < 0).mean():.3f}"})
        print(f"{e:6} {len(x):7d} {np.median(x):18.3f} {100 * (x < 0).mean():8.0f}%")
    write_csv(out / "tops_per_event.csv", list(top_rows[0]), top_rows)
    write_csv(out / "cooling_per_event.csv", list(cool_rows[0]), cool_rows)

    if best_frame and best_frame[2]:
        img, title, found = best_frame
        fig, ax = plt.subplots(figsize=(5, 4.5))
        im = ax.imshow(img, cmap="Greys", vmin=190, vmax=300)
        for x in found:
            ax.add_patch(plt.Circle((x["col"], x["row"]), 5, fill=False, ec="#ec4647", lw=1.5))
        ax.set_title(f"{title}: {len(found)} tops", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, label="K", fraction=0.046)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "tops_example.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    fastest = sorted((c for c in curves if c[0] == c[0]), key=lambda c: c[0])[:3]
    if fastest:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for slope, tm, m, wid in fastest:
            ax.plot(tm, m, marker="o", ms=3, label=f"{wid} ({slope:+.2f} K/min)")
        ax.set_xlabel("minutes after I0")
        ax.set_ylabel("min temperature in storm region (K)")
        ax.legend(fontsize=7)
        fig.savefig(out / "cooling_curves.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
