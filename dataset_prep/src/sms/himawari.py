"""Phase 3: GOES-trained methods, unchanged, on Himawari-9 Target-area typhoons (band 13).

Window: I0 = the first Target scan (R301) of a 10-minute timeline, hidden = that timeline's R302-R304
(2.5, 5 and 7.5 min, scored at t = 0.25, 0.5, 0.75), I1 = R301 of the next timeline. Windows whose
five scans do not share one grid (JMA moved the box) are skipped. Same normalization, the same
cold-centred 256-pixel patch rule (chosen from the two inputs only) and the same metrics as GOES.

    python -m sms.himawari --method rife --device cuda
    python -m sms.himawari --method ckpt --checkpoint runs/ft_tail_ref/best.pt --device cuda
    python -m sms.himawari --gif --checkpoint runs/ft_tail_ref/best.pt --device cuda
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path

import numpy as np

from .config import REPO_ROOT, load_config, reports_dir
from .dataset import select_patches
from .evaluate import aggregate, evaluate_patch, get_method, save_result
from .metrics import OFFSET_K, SCALE_K  # noqa: F401  (the same constants every method normalizes with)

TYPHOONS = ["mawar", "lan", "shanshan"]
HIDDEN_T = (0.25, 0.5, 0.75)
DATA_DIR = REPO_ROOT.parent / "data_himawari"
_NAME = re.compile(r"HS_H09_(\d{8}_\d{4})_B13_R30([1-4])_")


def read_typhoon(name: str) -> dict:
    """timeline -> (four scans' brightness temperature in K, one grid key per scan); cached as .npz."""
    folder, cache = DATA_DIR / name, DATA_DIR / name / "b13_cache.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: (z[f"bt_{k}"], list(z[f"grid_{k}"])) for k in z["timelines"]}
    from satpy import Scene

    scans: dict = {}
    for f in sorted(folder.glob("HS_H09_*_B13_R30*.DAT")):
        m = _NAME.search(f.name)
        scn = Scene(filenames=[str(f)], reader="ahi_hsd")
        scn.load(["B13"], calibration="brightness_temperature")
        area = scn["B13"].attrs["area"]
        grid = f"{area.shape}{tuple(np.round(area.area_extent, 1))}"
        scans.setdefault(m[1], {})[int(m[2])] = (scn["B13"].values.astype(np.float32), grid)
    out = {k: (np.stack([v[i][0] for i in (1, 2, 3, 4)]), [v[i][1] for i in (1, 2, 3, 4)])
           for k, v in sorted(scans.items()) if set(v) == {1, 2, 3, 4}}
    np.savez_compressed(cache, timelines=np.array(list(out)), **{f"bt_{k}": b for k, (b, _) in out.items()},
                        **{f"grid_{k}": np.array(g) for k, (_, g) in out.items()})
    return out


def windows(scans: dict):
    """(window id, 5 frames, (I-1, I2) or None) for every pair of timelines 10 minutes apart on one grid."""
    keys = sorted(scans)
    when = {k: dt.datetime.strptime(k, "%Y%m%d_%H%M") for k in keys}
    by_time = {when[k]: k for k in keys}
    for k in keys:
        nxt = by_time.get(when[k] + dt.timedelta(minutes=10))
        if nxt is None:
            continue
        bt, grids = scans[k]
        if len(set(grids) | {scans[nxt][1][0]}) > 1:
            continue  # the box moved within the window
        frames = np.concatenate([bt, scans[nxt][0][:1]]).astype(np.float64)
        before, after = by_time.get(when[k] - dt.timedelta(minutes=10)), by_time.get(when[k] + dt.timedelta(minutes=20))
        ctx = None
        if before and after and scans[before][1][0] == grids[0] == scans[after][1][0]:
            ctx = (scans[before][0][0].astype(np.float64), scans[after][0][0].astype(np.float64))
        yield k, frames, ctx


def evaluate_himawari(predict, typhoons=TYPHOONS) -> dict:
    cfg = load_config()
    t = np.array([0.0, *HIDDEN_T, 1.0])
    needs_ctx = getattr(predict, "needs_context", False)
    frames, patches, bt_range, n_windows = [], [], {}, 0
    for name in typhoons:
        scans = read_typhoon(name)
        bt_range[name] = [float(min(np.nanmin(b) for b, _ in scans.values())),
                          float(max(np.nanmax(b) for b, _ in scans.values()))]
        for k, seq, ctx in windows(scans):
            n_windows += 1
            valid = np.isfinite(seq)
            wid = f"{name}_{k}"
            cold = [p for p in select_patches(valid.all(axis=0), seq[0], seq[-1], wid, cfg["patches"]) if p["kind"] == "cold_centred"]
            if not cold or (needs_ctx and ctx is None):
                continue
            r, c, s = int(cold[0]["row0"]), int(cold[0]["col0"]), int(cold[0]["size"])
            crop = (slice(None), slice(r, r + s), slice(c, c + s))
            extra = [x[crop[1:]] for x in ctx] if needs_ctx else []
            pred = np.asarray(predict(seq[0][crop[1:]], seq[-1][crop[1:]], t[1:-1], *extra))
            fr, pr = evaluate_patch(seq[crop], valid[crop], pred, t, 600.0, storm=True)
            ids = {"event_id": name, "window_id": wid, "patch_id": f"{wid}_p0", "kind": "cold_centred"}
            frames += [ids | f for f in fr]
            patches.append(ids | pr)
    result = aggregate(frames, patches)
    result["coverage"] = {"n_patches": len(patches), "n_windows": n_windows, "n_windows_with_cold_centred": len(patches)}
    result["frames"], result["patches"], result["bt_range_K"] = frames, patches, bt_range
    return result


def make_gif(predicts: dict, typhoons=TYPHOONS, fps: float = 2.0) -> Path:
    """Real frames beside each method for the window with the coldest true core (a fixed rule), coldest spot circled."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    cfg, t = load_config(), np.array([0.0, *HIDDEN_T, 1.0])
    best = None
    for name in typhoons:
        for k, seq, _ in windows(read_typhoon(name)):
            cold = [p for p in select_patches(np.isfinite(seq).all(axis=0), seq[0], seq[-1], k, cfg["patches"])
                    if p["kind"] == "cold_centred"]
            if cold:
                r, c, s = int(cold[0]["row0"]), int(cold[0]["col0"]), int(cold[0]["size"])
                crop = seq[:, r:r + s, c:c + s]
                if best is None or np.nanmin(crop[1:-1]) < best[0]:
                    best = (float(np.nanmin(crop[1:-1])), f"{name}_{k}", crop)
    _, wid, true = best
    panels = {"Real": true} | {label: np.concatenate([true[:1], np.asarray(f(true[0], true[-1], t[1:-1])), true[-1:]])
                               for label, f in predicts.items()}
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.5))
    ims, circles, titles = [], [], []
    for ax, (label, seq) in zip(axes, panels.items()):
        ims.append(ax.imshow(seq[0], cmap="Greys", vmin=190, vmax=300, interpolation="nearest"))
        circles.append(ax.add_patch(plt.Circle((0, 0), 9, fill=False, ec="#ec4647", lw=2)))
        titles.append(ax.set_title(label, fontsize=9))
        ax.set_xticks([])
        ax.set_yticks([])
    sup = fig.suptitle("", fontsize=10)

    def draw(k):
        for im, circ, title, (label, seq) in zip(ims, circles, titles, panels.items()):
            im.set_data(seq[k])
            r, c = np.unravel_index(np.nanargmin(seq[k]), seq[k].shape)
            circ.center = (c, r)
            title.set_text(f"{label}\ncoldest {np.nanmin(seq[k]):.1f} K")
        sup.set_text(f"Himawari-9 {wid}, minute {2.5 * k:.1f} ({'input' if k in (0, 4) else 'hidden'})")
        return ims + circles + titles + [sup]

    out = reports_dir() / "final" / "himawari"
    out.mkdir(parents=True, exist_ok=True)
    gif = out / f"demo_{wid}.gif"
    FuncAnimation(fig, draw, frames=range(5)).save(gif, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return gif


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=["blend", "flow", "rife", "ckpt"])
    p.add_argument("--gif", action="store_true", help="blend, zero-shot RIFE and --checkpoint side by side")
    p.add_argument("--checkpoint")
    p.add_argument("--rife-dir", default=str(REPO_ROOT.parent / "Practical-RIFE"))
    p.add_argument("--device")
    args = p.parse_args(argv)
    if args.gif:
        predicts = {"Linear blend": get_method("blend"), "RIFE zero-shot": get_method("rife", args.rife_dir, args.device),
                    f"Trained: {Path(args.checkpoint).parent.name}": get_method("ckpt", args.rife_dir, args.device, args.checkpoint)}
        print("written", make_gif(predicts))
        return 0
    name = Path(args.checkpoint).parent.name if args.method == "ckpt" else args.method
    result = evaluate_himawari(get_method(args.method, args.rife_dir, args.device, args.checkpoint))
    out = save_result(result, "himawari", name)
    (out.parent / "bt_range.json").write_text(json.dumps(result["bt_range_K"], indent=2), encoding="utf-8")
    o, c = result["overall"], result["coverage"]
    print(f"{name} on Himawari: {c['n_patches']} of {c['n_windows']} windows scored -> {out}")
    for k in ("rapid_mae", "mae", "min_err", "cold_iou", "edge_ratio", "f1", "curve_err"):
        print(f"  {k:12} {o.get(k, float('nan')):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
