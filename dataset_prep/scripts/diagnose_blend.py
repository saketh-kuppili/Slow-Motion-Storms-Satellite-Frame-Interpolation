"""Where does RIFE's core warming come from: the flow (warped frames already warm) or the blend?

For every hidden frame of the validation cold-centred patches, the coldest-spot error of RIFE's two warped
inputs I0w and I1w (before blending), of the colder of the two at each pixel, and of RIFE's blended output.

    python scripts/diagnose_blend.py --device cuda                                  # zero-shot RIFE
    python scripts/diagnose_blend.py --device cuda --checkpoint runs/ft_l1/best.pt  # a fine-tuned RIFE

Writes reports/final/validation/blend_diagnostic_<model>.csv and prints the means.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from sms import metrics as M
from sms.acquire import write_csv
from sms.config import REPO_ROOT, reports_dir
from sms.dataset import load_index, read_sample
from sms.metrics import OFFSET_K, SCALE_K
from sms.rife import load_rife, rife_parts
from sms.train import load_checkpoint, pick_device

FIELDS = ["window_id", "k", "min_err_I0w", "min_err_I1w", "min_err_colder", "min_err_blend", "recon_err_K"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint")
    p.add_argument("--rife-dir", default=str(REPO_ROOT.parent / "Practical-RIFE"))
    p.add_argument("--device")
    args = p.parse_args(argv)
    device = pick_device(args.device)
    model = load_checkpoint(args.checkpoint, args.rife_dir, device)._rife if args.checkpoint else load_rife(args.rife_dir, str(device))
    name = Path(args.checkpoint).parent.name if args.checkpoint else "rife"

    windows, patches = load_index("validation")
    by_id = {w["window_id"]: w for w in windows}
    rows = []
    for q in (q for q in patches if q["kind"] == "cold_centred"):
        w = by_id[q["window_id"]]
        s = read_sample(w, q)
        true, valid, t = s["core_bt_K"].astype(np.float64), s["core_valid"], s["t_fractions"]
        tensor = lambda a: torch.from_numpy(((a - OFFSET_K) / SCALE_K).astype(np.float32))[None, None].to(device)  # noqa: E731
        x0, x1 = tensor(true[0]), tensor(true[-1])
        for k in range(1, len(t) - 1):
            with torch.no_grad():
                w0, w1, _, out, recon = rife_parts(model, x0, x1, t[k])
            K = {n: OFFSET_K + SCALE_K * a[0, 0].float().cpu().numpy() for n, a in (("I0w", w0), ("I1w", w1), ("blend", out))}
            K["colder"] = np.minimum(K["I0w"], K["I1w"])
            region = M.storm_region(true[k], valid[k])
            err = {n: M.cold_core_metrics(K[n], true[k], valid[k], region=region)["min_err"] for n in K}
            rows.append({"window_id": w["window_id"], "k": k, **{f"min_err_{n}": f"{v:+.4f}" for n, v in err.items()},
                         "recon_err_K": f"{SCALE_K * recon:.4f}"})
    out = reports_dir() / "final" / "validation" / f"blend_diagnostic_{name}.csv"
    write_csv(out, FIELDS, rows)
    print(f"{name}: {len(rows)} hidden frames -> {out}")
    for f in FIELDS[2:]:
        print(f"  mean {f:16} {np.mean([float(r[f]) for r in rows]):+.3f} K")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
