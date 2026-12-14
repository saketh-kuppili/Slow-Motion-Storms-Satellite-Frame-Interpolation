"""The slide demo on a storm outside the dataset: download, pick the window by rule, animate.

Default: Hurricane Melissa, 28 Oct 2025, 13:00-17:00 UTC (GOES-19 1-minute mesoscale, before the
Category 5 landfall on Jamaica). The models never saw this storm, this satellite in training, or 2025.

    python scripts/demo_new_storm.py --device cuda
    python scripts/demo_new_storm.py --name may16 --start 2025-05-16T18:00 --hours 4 --device cuda

Steps
1. Download Band 13 mesoscale scans (M1 and M2) for the time range to data/raw/new_storms/<name>/.
2. Convert to brightness temperature with the pipeline's own functions (read_scan, Planck, DQF = 0).
3. Build every 10-minute window as the dataset does: 11 scans one minute apart (within 15 s), one grid,
   a window every 5 minutes; crop the 256-pixel cold-centred patch chosen from I0 and I1 only.
4. Rule: among windows whose crop is colder than 215 K somewhere in I0 or I1, take the one with the
   largest mean |T(10 min) - T(0)| in the crop: the storm that changes most.
5. Animate real | baseline (L1) | ours (cold-tail) with make_demo.py's layout, and score both models.

No FINAL_TEST is needed: this storm is in no split. Writes reports/final/demo_new/<name>/.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
from pathlib import Path

import numpy as np

COLD_CORE_K = 215.0  # the overshooting-top candidate threshold: the crop must hold a real cold core


def find_windows(times_s: np.ndarray, grids: list[str], tol_s: float = 15.0, stride: int = 5) -> list[list[int]]:
    """Scan indices of every 11-scan window: one scan per minute (within tol_s), all on one grid.

    Starts every `stride` minutes from the first scan; with 30-second imaging the nearest scan to each
    minute is used, as in the dataset."""
    windows, t0 = [], times_s[0]
    for start in np.arange(t0, times_s[-1] - 600 + tol_s, 60.0 * stride):
        idx = [int(np.argmin(np.abs(times_s - (start + 60 * k)))) for k in range(11)]
        if all(abs(times_s[i] - (start + 60 * k)) <= tol_s for k, i in enumerate(idx)) and len({grids[i] for i in idx}) == 1:
            windows.append(idx)
    return windows


def change_score(bt: np.ndarray, valid: np.ndarray) -> float:
    """Mean |T(10 min) - T(0)| over pixels valid in both inputs: how much the storm changed."""
    ok = valid[0] & valid[-1]
    return float(np.mean(np.abs(bt[-1] - bt[0])[ok])) if ok.any() else 0.0


def download(satellite: str, start: dt.datetime, end: dt.datetime, folder: Path) -> dict[str, list[Path]]:
    from sms.acquire import list_abi_files, s3

    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for sector in ("M1", "M2"):
        files = list_abi_files(satellite, "ABI-L1b-RadM", start, end, scene=sector, channel=13)
        paths = []
        for i, f in enumerate(files, start=1):
            path = folder / Path(f["key"]).name
            if not path.exists():
                part = path.with_suffix(".part")
                s3().get(f"{f['bucket']}/{f['key']}", str(part))
                part.replace(path)
            paths.append(path)
            if i % 50 == 0:
                print(f"  {sector}: {i}/{len(files)} files")
        out[sector] = paths
        print(f"  {sector}: {len(paths)} scans")
    return out


def load_sector(paths: list[Path], usable_dqf) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Times (s), grid ids, brightness temperature (float32) and validity of every scan of one sector."""
    from sms.preprocess import brightness_temperature, read_scan, valid_mask

    times, grids, bts, valids = [], [], [], []
    for p in paths:
        s = read_scan(p)
        bt = brightness_temperature(s["radiance"], s["planck"])
        times.append(s["time_mid"].timestamp())
        grids.append(s["grid"])
        bts.append(bt.astype(np.float32))
        valids.append(valid_mask(bt, s["dqf"], usable_dqf))
    return np.array(times), grids, bts, valids  # the grid id includes the shape, so a moved box splits windows


def main(argv=None) -> int:
    from sms import metrics as M
    from sms.config import REPO_ROOT, load_config, reports_dir
    from sms.dataset import select_patches
    from sms.evaluate import get_method
    import make_demo  # the same layout, colours and saving as the E04 demo

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="melissa")
    p.add_argument("--satellite", default="goes19")
    p.add_argument("--start", default="2025-10-28T13:00", help="UTC")
    p.add_argument("--hours", type=float, default=4.0)
    p.add_argument("--rife-dir", default=str(REPO_ROOT.parent / "Practical-RIFE"))
    p.add_argument("--device")
    args = p.parse_args(argv)
    cfg = load_config()
    start = dt.datetime.fromisoformat(args.start).replace(tzinfo=dt.timezone.utc)
    end = start + dt.timedelta(hours=args.hours)

    print(f"downloading {args.satellite} Band 13 mesoscale scans, {start:%Y-%m-%d %H:%M}-{end:%H:%M} UTC")
    sectors = download(args.satellite, start, end, REPO_ROOT / "data" / "raw" / "new_storms" / args.name)

    candidates = []  # (score, sector, window id, crop, t fractions)
    for sector, paths in sectors.items():
        if len(paths) < 11:
            continue
        times, grids, bts, valids = load_sector(paths, cfg["quality"]["usable_dqf"])
        for idx in find_windows(times, grids):
            bt = np.stack([bts[i] for i in idx]).astype(np.float64)
            valid = np.stack([valids[i] for i in idx])
            wid = f"{args.name}_{sector}_{dt.datetime.fromtimestamp(times[idx[0]], dt.timezone.utc):%H%M}"
            cold = [q for q in select_patches(valid.all(axis=0), bt[0], bt[-1], wid, cfg["patches"])
                    if q["kind"] == "cold_centred"]
            if not cold:
                continue
            r, c, s = int(cold[0]["row0"]), int(cold[0]["col0"]), int(cold[0]["size"])
            crop, vcrop = bt[:, r:r + s, c:c + s], valid[:, r:r + s, c:c + s]
            if min(crop[0][vcrop[0]].min(), crop[-1][vcrop[-1]].min()) >= COLD_CORE_K:
                continue
            t = (times[idx] - times[idx[0]]) / (times[idx[-1]] - times[idx[0]])
            candidates.append((change_score(crop, vcrop), sector, wid, crop, vcrop, t))
    if not candidates:
        raise SystemExit("no complete window with a cold core; try another time range")

    candidates.sort(key=lambda x: -x[0])
    out = reports_dir() / "final" / "demo_new" / args.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "candidates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "window", "sector", "mean_abs_change_K", "coldest_input_K"])
        for rank, (score, sector, wid, crop, vcrop, _) in enumerate(candidates, start=1):
            w.writerow([rank, wid, sector, f"{score:.3f}", f"{min(crop[0][vcrop[0]].min(), crop[-1][vcrop[-1]].min()):.1f}"])
    score, sector, wid, true, valid, t = candidates[0]
    print(f"{len(candidates)} candidate windows; chosen {wid} (mean change {score:.2f} K)")

    regions = [M.storm_region(true[k], valid[k]) for k in range(11)]
    panels, lines = [], []
    for label, colour, ckpt in make_demo.PANELS:
        if ckpt is None:
            seq = true
        else:
            predict = get_method("ckpt", args.rife_dir, args.device, str(REPO_ROOT / ckpt))
            seq = np.concatenate([true[:1], np.asarray(predict(true[0], true[10], t[1:10]), dtype=np.float64), true[10:]])
            core = [M.cold_core_metrics(seq[k], true[k], valid[k], region=regions[k])["min_err"] for k in range(1, 10)]
            mae = [float(np.mean(np.abs(seq[k] - true[k])[valid[k]])) for k in range(1, 10)]
            lines.append(f"{label}: coldest-spot error {np.nanmean(core):+.2f} K, MAE {np.mean(mae):.2f} K")
        panels.append((label, colour, seq))
    gif, png = make_demo.save(make_demo.render(panels, regions), out)
    summary = [f"{args.name}: window {wid} ({args.satellite} {sector}), mean change {score:.2f} K", *lines]
    (out / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"written {gif}, {png}, candidates.csv and summary.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
