"""The slide demo: real frames | baseline (L1) | ours (cold-tail), with each panel's coldest spot circled.

Window E04_M2_C13_seg00_g10_i0020 (test split, Northern Plains derecho): 11 frames, 0 to 10 minutes,
2 fps, looping. Frames 0 and 10 are the inputs; the others show "t = N min". Each panel gives its
coldest temperature in K, found inside the true storm region (as make_gif.py does).

E04 is a test storm, so set FINAL_TEST=1 for this one command. It only draws frames from the models
frozen before the test run; it scores nothing.

    $env:FINAL_TEST = "1"
    python scripts/make_demo.py --device cuda
    Remove-Item Env:FINAL_TEST

Writes reports/final/demo/demo.gif and demo_k5.png (the minute-5 still), both 1600 x 1008 px,
saved with Pillow so no matplotlib metadata is embedded.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

WINDOW = "E04_M2_C13_seg00_g10_i0020"
PANELS = [  # (label, colour, checkpoint relative to dataset_prep; None = the real frames)
    ("Real", "#000000", None),
    ("Baseline (L1)", "#F47230", "runs/ft_l1_ref/best.pt"),
    ("Ours (cold-tail)", "#257DE0", "runs/ft_tail_ref/best.pt"),
]
BT_LIMITS_K = (190.0, 300.0)  # gray_r: cold = white
SIZE_PX, DPI = (1600, 1008), 100
FRAME_MS = 500                # 2 fps
STILL_K = 5


def coldest_in_region(img: np.ndarray, region: np.ndarray) -> tuple[int, int, float]:
    masked = np.where(region, img, np.inf) if region.any() else img
    r, c = np.unravel_index(np.argmin(masked), img.shape)
    return int(r), int(c), float(img[r, c])


def render(panels: list[tuple[str, str, np.ndarray]], regions: list[np.ndarray]) -> list[np.ndarray]:
    """One RGB image (1008 x 1600 x 3) per frame; panels are (label, colour, (n + 1, H, W) kelvin)."""
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    n = panels[0][2].shape[0] - 1
    fig = plt.figure(figsize=(SIZE_PX[0] / DPI, SIZE_PX[1] / DPI), dpi=DPI, facecolor="white")
    side, gap = 0.30, 0.03                        # panel width as a fraction of 1600 px
    height = side * SIZE_PX[0] / SIZE_PX[1]       # keep the panels square
    left0 = (1 - 3 * side - 2 * gap) / 2
    images, circles, titles = [], [], []
    for j, (label, colour, seq) in enumerate(panels):
        ax = fig.add_axes([left0 + j * (side + gap), 0.27, side, height])
        images.append(ax.imshow(seq[0], cmap="gray_r", vmin=BT_LIMITS_K[0], vmax=BT_LIMITS_K[1],
                                interpolation="nearest"))
        circles.append(ax.add_patch(plt.Circle((0, 0), 9, fill=False, ec=colour, lw=3)))
        titles.append(ax.set_title("", fontsize=24, color=colour, pad=14, linespacing=1.4))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(colour)
            spine.set_linewidth(2)
    cax = fig.add_axes([0.30, 0.15, 0.40, 0.025])
    bar = fig.colorbar(images[0], cax=cax, orientation="horizontal")
    bar.set_label("brightness temperature (K), colder = whiter", fontsize=16)
    bar.ax.tick_params(labelsize=14)

    frames = []
    for k in range(n + 1):
        when = "input" if k in (0, n) else f"t = {k} min"
        for img, circ, title, (label, _, seq) in zip(images, circles, titles, panels):
            img.set_data(seq[k])
            r, c, v = coldest_in_region(seq[k], regions[k])
            circ.center = (c, r)
            title.set_text(f"{label}\n{when}   coldest {v:.1f} K")
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return frames


def save(frames: list[np.ndarray], out: Path) -> tuple[Path, Path]:
    """demo.gif (looping, one shared palette) and demo_k5.png, written by Pillow without metadata."""
    out.mkdir(parents=True, exist_ok=True)
    rgb = [Image.fromarray(f) for f in frames]
    palette = rgb[0].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    gif_frames = [palette] + [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in rgb[1:]]
    gif, png = out / "demo.gif", out / f"demo_k{STILL_K}.png"
    gif_frames[0].save(gif, save_all=True, append_images=gif_frames[1:], duration=FRAME_MS, loop=0)
    rgb[STILL_K].save(png)
    return gif, png


def main(argv=None) -> int:
    from sms import metrics as M
    from sms.config import REPO_ROOT, reports_dir
    from sms.dataset import load_index, read_sample
    from sms.evaluate import get_method

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--window", default=WINDOW)
    p.add_argument("--rife-dir", default=str(REPO_ROOT.parent / "Practical-RIFE"))
    p.add_argument("--device")
    args = p.parse_args(argv)

    windows, patches = load_index("test")  # raises unless FINAL_TEST=1
    w = next((x for x in windows if x["window_id"] == args.window), None)
    if w is None:
        raise SystemExit(f"window {args.window} is not in the test split")
    patch = next(x for x in patches if x["window_id"] == args.window and x["kind"] == "cold_centred")
    s = read_sample(w, patch)
    true, valid, t = s["core_bt_K"].astype(np.float64), s["core_valid"], s["t_fractions"]
    n = true.shape[0] - 1
    regions = [M.storm_region(true[k], valid[k]) for k in range(n + 1)]

    panels = []
    for label, colour, ckpt in PANELS:
        if ckpt is None:
            seq = true
        else:
            predict = get_method("ckpt", args.rife_dir, args.device, str(REPO_ROOT / ckpt))
            hidden = np.asarray(predict(true[0], true[n], t[1:n]), dtype=np.float64)
            seq = np.concatenate([true[:1], hidden, true[n:]])
        panels.append((label, colour, seq))
        print(f"  {label}: coldest per minute " + " ".join(f"{coldest_in_region(seq[k], regions[k])[2]:.1f}"
                                                         for k in range(n + 1)))

    gif, png = save(render(panels, regions), reports_dir() / "final" / "demo")
    print(f"written {gif} and {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
