"""Week 4: the side-by-side GIF demo, with each panel's coldest spot circled.

Panels: the real frames, linear blend, zero-shot RIFE and one trained checkpoint, over the 11 frames of a
window (I0, nine hidden minutes, I1). The circle marks each panel's coldest pixel inside the true storm
region, and the title gives its temperature, so the warming of the core is visible minute by minute.

The window is chosen by rule, not by eye:
    default        the window with the fastest true cooling burst (as in fig_cooling_curves.png)
    --failure M    method M's worst window by min-temperature error (rank 1 in failure_cases.csv)
    --window ID    a specific window, e.g. one already named in the report

    python scripts/make_gif.py --device cuda
    python scripts/make_gif.py --device cuda --failure ft_l1_ref
    python scripts/make_gif.py --device cuda --checkpoint runs/ft_cold_ref/best.pt

Writes reports/final/<split>/demo_<window>.gif and a still of the middle frame, demo_<window>_k5.png.
Needs scripts/make_report.py to have run first (it reads its outputs to choose the window).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from sms import metrics as M  # noqa: E402
from sms.config import REPO_ROOT, reports_dir  # noqa: E402
from sms.dataset import load_index, read_sample  # noqa: E402
from sms.evaluate import get_method  # noqa: E402

BT_LIMITS_K = (190.0, 300.0)  # cold = white, the infrared convention


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def choose_window(split: str, failure: str | None, window: str | None) -> str:
    if window:
        return window
    if failure:
        rows = [r for r in read_csv(reports_dir() / "final" / split / "failure_cases.csv")
                if r["method"] == failure and r["rank"] == "1"]
        if not rows:
            raise SystemExit(f"no failure case for {failure}; run scripts/make_report.py first")
        return rows[0]["window_id"]
    rows = [r for r in read_csv(reports_dir() / "eval" / split / "blend" / "patches.csv")
            if r["kind"] == "cold_centred" and r["peak_cool_true"] not in ("", "nan")]
    if not rows:
        raise SystemExit("no blend results; run `python -m sms.evaluate run --method blend` first")
    return min(rows, key=lambda r: float(r["peak_cool_true"]))["window_id"]


def coldest_in_region(img: np.ndarray, region: np.ndarray) -> tuple[int, int, float]:
    masked = np.where(region, img, np.inf) if region.any() else img
    r, c = np.unravel_index(np.argmin(masked), img.shape)
    return int(r), int(c), float(img[r, c])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="validation", choices=["validation", "test"])
    p.add_argument("--window")
    p.add_argument("--failure", help="a method name: show its worst window")
    p.add_argument("--checkpoint", default="runs/ft_l1_ref/best.pt")
    p.add_argument("--rife-dir", default=str(REPO_ROOT.parent / "Practical-RIFE"))
    p.add_argument("--device")
    p.add_argument("--fps", type=float, default=2.0)
    args = p.parse_args(argv)

    wid = choose_window(args.split, args.failure, args.window)
    windows, patches = load_index(args.split, allow_test=args.split == "test")
    w = next((x for x in windows if x["window_id"] == wid), None)
    if w is None:
        raise SystemExit(f"window {wid} is not in the {args.split} split")
    patch = next(x for x in patches if x["window_id"] == wid and x["kind"] == "cold_centred")
    s = read_sample(w, patch)
    true, valid, t = s["core_bt_K"].astype(np.float64), s["core_valid"], s["t_fractions"]
    n = true.shape[0] - 1
    regions = [M.storm_region(true[k], valid[k]) for k in range(n + 1)]

    ckpt_name = Path(args.checkpoint).parent.name
    panels = {"Real": true}
    for label, method, extra in (("Linear blend", "blend", {}), ("RIFE zero-shot", "rife", {}),
                                 (f"Trained: {ckpt_name}", "ckpt", {"checkpoint": args.checkpoint})):
        predict = get_method(method, args.rife_dir, args.device, extra.get("checkpoint"))
        hidden = np.asarray(predict(true[0], true[n], t[1:n]), dtype=np.float64)
        panels[label] = np.concatenate([true[:1], hidden, true[n:]])
        print(f"  {label}: done")

    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.5))
    images, circles, titles = [], [], []
    for ax, (label, seq) in zip(axes, panels.items()):
        im = ax.imshow(seq[0], cmap="Greys", vmin=BT_LIMITS_K[0], vmax=BT_LIMITS_K[1], interpolation="nearest")
        r, c, _ = coldest_in_region(seq[0], regions[0])
        circ = plt.Circle((c, r), 9, fill=False, ec="#ec4647", lw=2)
        ax.add_patch(circ)
        ax.set_xticks([])
        ax.set_yticks([])
        images.append(im)
        circles.append(circ)
        titles.append(ax.set_title(label, fontsize=9))
    sup = fig.suptitle("", fontsize=10)
    fig.colorbar(images[0], ax=axes, fraction=0.012, pad=0.01, label="K")

    def draw(k: int):
        for im, circ, title, (label, seq) in zip(images, circles, titles, panels.items()):
            im.set_data(seq[k])
            r, c, v = coldest_in_region(seq[k], regions[k])
            circ.center = (c, r)
            title.set_text(f"{label}\ncoldest {v:.1f} K")
        kind = "input" if k in (0, n) else "hidden"
        sup.set_text(f"{wid}  minute {k} ({kind})")
        return images + circles + titles + [sup]

    out = reports_dir() / "final" / args.split
    out.mkdir(parents=True, exist_ok=True)
    anim = FuncAnimation(fig, draw, frames=range(n + 1), blit=False)
    gif = out / f"demo_{wid}.gif"
    anim.save(gif, writer=PillowWriter(fps=args.fps))
    draw(n // 2)
    fig.savefig(out / f"demo_{wid}_k{n // 2}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"written {gif} and its middle-frame still")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
