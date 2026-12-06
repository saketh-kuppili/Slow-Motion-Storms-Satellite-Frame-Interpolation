"""Check that each event has real cold storm cores (one-time, like select_events.py).

The science-task metrics (overshooting tops, cooling rate) need storms whose cloud tops get very
cold, about 210 K or colder. This script reads every frame of every processed segment and records
the coldest valid pixel, the 1st-percentile temperature and the cold-cloud fractions, per frame
and per event. It changes nothing in the dataset: the split is frozen, so the result only decides
which events the science-task metrics are reported on.

A frame counts as "deep" when at least MIN_DEEP_PIXELS valid pixels are below DEEP_CORE_K.
Requiring a few pixels, not one, keeps a single noisy pixel from passing the check.
An event has a strong cold core when at least MIN_DEEP_FRAME_FRACTION of its frames are deep.

    python scripts/check_cold_cores.py                  # every processed event
    python scripts/check_cold_cores.py --events E05 G01
"""

from __future__ import annotations

import argparse

import numpy as np

from sms.acquire import write_csv
from sms.config import REPO_ROOT, from_portable, load_config, load_events, load_splits, reports_dir, split_of
from sms.preprocess import j2000_to_datetime, open_segment, read_frames, read_segment, read_segment_index, valid_mask

DEEP_CORE_K = 210.0           # plan: cores should reach about 210 K or colder
COLD_K = 220.0                # same as patches.cold_threshold_K in base.yaml
MIN_DEEP_PIXELS = 4           # 2 x 2 pixels, about 4 km x 4 km: the size of a small overshooting top
MIN_DEEP_FRAME_FRACTION = 0.5

FRAME_FIELDS = ["event_id", "split", "segment_id", "frame", "time_mid_utc", "n_valid", "min_K", "p01_K",
                "cold220_fraction", "n_below_210"]
EVENT_FIELDS = ["event_id", "split", "n_frames", "min_K", "median_frame_min_K", "median_frame_p01_K",
                "median_cold220_fraction", "fraction_deep_frames", "strong_cold_core"]


def frame_stats(bt_K: np.ndarray, valid: np.ndarray) -> dict:
    """Coldest pixel, 1st percentile, cold fraction and deep-pixel count over the valid pixels of one frame."""
    v = bt_K[valid]
    if v.size == 0:
        return {"n_valid": 0, "min_K": float("nan"), "p01_K": float("nan"), "cold220_fraction": float("nan"),
                "n_below_210": 0}
    return {"n_valid": int(v.size), "min_K": float(v.min()), "p01_K": float(np.percentile(v, 1)),
            "cold220_fraction": float(np.mean(v < COLD_K)), "n_below_210": int(np.count_nonzero(v < DEEP_CORE_K))}


def event_summary(frames: list[dict]) -> dict:
    """One event's frames summarised; ``strong_cold_core`` is the pass/fail of the plan's 210 K check."""
    mins = np.array([f["min_K"] for f in frames], dtype=float)
    p01s = np.array([f["p01_K"] for f in frames], dtype=float)
    cold = np.array([f["cold220_fraction"] for f in frames], dtype=float)
    deep = np.array([f["n_below_210"] >= MIN_DEEP_PIXELS for f in frames])
    has = np.isfinite(mins)
    frac = float(deep[has].mean()) if has.any() else 0.0
    return {"n_frames": len(frames),
            "min_K": float(np.nanmin(mins)) if has.any() else float("nan"),
            "median_frame_min_K": float(np.nanmedian(mins)) if has.any() else float("nan"),
            "median_frame_p01_K": float(np.nanmedian(p01s)) if has.any() else float("nan"),
            "median_cold220_fraction": float(np.nanmedian(cold)) if has.any() else float("nan"),
            "fraction_deep_frames": frac, "strong_cold_core": frac >= MIN_DEEP_FRAME_FRACTION}


def _fmt(row: dict) -> dict:
    return {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--events", nargs="+", help="event ids (default: every processed event)")
    args = p.parse_args(argv)
    cfg = load_config()
    owner = split_of(load_splits(REPO_ROOT / cfg["splits"]["file"], load_events()["events"]))
    usable = cfg["quality"]["usable_dqf"]

    segments = [s for s in read_segment_index() if not args.events or s["event_id"] in args.events]
    if not segments:
        raise SystemExit("no processed segments found; run `sms process` first")

    frames_by_event: dict[str, list[dict]] = {}
    for seg in segments:
        path = from_portable(seg["path"])
        times = read_segment(path)["time_mid"]
        ds = open_segment(path)
        try:
            for k in range(len(times)):
                bt, dqf = read_frames(ds, k)
                row = {"event_id": seg["event_id"], "split": owner.get(seg["event_id"], "unassigned"),
                       "segment_id": seg["segment_id"], "frame": k,
                       "time_mid_utc": j2000_to_datetime(float(times[k])).isoformat(timespec="seconds"),
                       **frame_stats(bt, valid_mask(bt, dqf, usable))}
                frames_by_event.setdefault(seg["event_id"], []).append(row)
        finally:
            ds.close()
        print(f"  read {seg['segment_id']}: {len(times)} frames")

    events = [{"event_id": e, "split": owner.get(e, "unassigned"), **event_summary(rows)}
              for e, rows in sorted(frames_by_event.items())]
    out = reports_dir() / "cold_cores"
    write_csv(out / "frame_stats.csv", FRAME_FIELDS, [_fmt(r) for rows in frames_by_event.values() for r in rows])
    write_csv(out / "event_summary.csv", EVENT_FIELDS, [_fmt(r) for r in events])

    print(f"\n{'event':6} {'split':10} {'frames':>6} {'min K':>7} {'med min':>8} {'med p01':>8} {'deep %':>7}  strong")
    for r in events:
        print(f"{r['event_id']:6} {r['split']:10} {r['n_frames']:6d} {r['min_K']:7.1f} {r['median_frame_min_K']:8.1f} "
              f"{r['median_frame_p01_K']:8.1f} {100 * r['fraction_deep_frames']:6.0f}%  {'yes' if r['strong_cold_core'] else 'NO'}")
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
