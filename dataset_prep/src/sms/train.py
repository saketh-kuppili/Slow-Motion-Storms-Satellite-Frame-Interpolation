"""Phase 5 training: fine-tune RIFE, or train the refinement U-Net on top of a frozen base.

The four planned runs (a 2 x 2 ablation: loss x refinement), fixed before any training result:

    python -m sms.train --run ft_l1       --model rife   --loss l1
    python -m sms.train --run ft_cold     --model rife   --loss cold
    python -m sms.train --run ft_l1_ref   --model refine --base rife --base-ckpt runs/ft_l1/best.pt   --loss l1
    python -m sms.train --run ft_cold_ref --model refine --base rife --base-ckpt runs/ft_cold/best.pt --loss cold

Cold-tail loss (Phase 1): python -m sms.train --run ft_tail --model rife --loss tail
                          python -m sms.train --run ft_tail_ref --model refine --base rife --base-ckpt runs/ft_tail/best.pt --loss tail

Fallback, only if fine-tuning RIFE is unstable (plan: decide by Nov 30, now by the first two runs):

    python -m sms.train --run unet_cold   --model refine --base blend --loss cold

First, always:  python -m sms.train --run smoke --model rife --loss cold --dry-run

Fixed rules (spec "ground rules"): training uses only the train split; every `--eval-every` epochs the
checkpoint is scored on the full validation split with sms.evaluate; best.pt is the checkpoint with the
lowest validation rapid-change MAE (the primary endpoint) for every run, whatever its loss.
Checkpoints go to runs/<run>/ (git-ignored); the log goes to reports/train/<run>/log.csv.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .acquire import write_csv
from .config import REPO_ROOT, reports_dir
from .metrics import COLD_AREA_K, OFFSET_K, SCALE_K
from .models import Interpolator
from .rife import load_rife
from .torch_data import StormWindows

COLD_ALPHA = 4.0          # cold-weighted loss: pixels below 220 K count 1 + 4 = 5 times (fixed before results)
CHARBONNIER_EPS = 1e-3    # in normalized units, about 0.14 K
TAIL_FRACTION = 0.01      # cold-tail loss: the coldest 1% of each patch (655 of 65,536 pixels)
TAIL_WEIGHT = 1.0         # lambda in L1 + lambda * tail (fixed before results)
SELECT_KEY = "rapid_mae"  # best checkpoint = lowest validation rapid-change MAE (primary endpoint)
LOG_KEYS = ["rapid_mae", "mae", "psnr", "ssim", "min_err", "p01_err", "cold_area_ratio", "edge_ratio", "f1",
            "curve_err", "peak_cool_err"]


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------- loss
def tail_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """L1 between the sorted coldest 1% of pixels of prediction and truth, per patch.

    It ignores where the cold pixels are, so a slightly misplaced cold spot is not punished twice.
    Invalid pixels are filled with the same large value on both sides, so they cancel out.
    """
    B = pred.shape[0]
    p = pred.masked_fill(~valid, 10.0).reshape(B, -1)
    q = target.masked_fill(~valid, 10.0).reshape(B, -1)
    k = max(1, math.ceil(TAIL_FRACTION * p.shape[1]))
    return (torch.topk(p, k, dim=1, largest=False).values - torch.topk(q, k, dim=1, largest=False).values).abs().mean()


def interp_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, kind: str,
                alpha: float = COLD_ALPHA) -> torch.Tensor:
    """Charbonnier (smooth L1) over valid pixels. kind="cold" weights pixels truly below 220 K by 1 + alpha;
    kind="tail" adds TAIL_WEIGHT x tail_loss to the plain loss."""
    w = valid.to(pred.dtype)
    if kind == "cold":
        target_K = OFFSET_K + SCALE_K * target
        w = w * (1.0 + alpha * (target_K < COLD_AREA_K).to(pred.dtype))
    elif kind not in ("l1", "tail"):
        raise ValueError(f"loss must be l1, cold or tail, not {kind!r}")
    err = torch.sqrt((pred - target) ** 2 + CHARBONNIER_EPS ** 2)
    loss = (err * w).sum() / w.sum().clamp_min(1.0)
    return loss + TAIL_WEIGHT * tail_loss(pred, target, valid) if kind == "tail" else loss


# ---------------------------------------------------------------- building and saving models
def build_model(model: str, base: str, rife_dir: str | None, base_ckpt: str | None, device,
                context: bool = False) -> Interpolator:
    rife = None
    if model == "rife" or base == "rife":
        if not rife_dir:
            raise SystemExit("--rife-dir is required when RIFE is the model or the base")
        rife = load_rife(rife_dir, str(device))
        if base_ckpt:
            ck = torch.load(base_ckpt, map_location=device, weights_only=False)
            if ck["model"] != "rife":
                raise SystemExit(f"--base-ckpt must be a fine-tuned RIFE checkpoint, got {ck['model']}")
            rife.flownet.load_state_dict(ck["state"])
    return Interpolator(model, rife, base=base, context=context).to(device)


def save_checkpoint(path: Path, net: Interpolator, args, epoch: int, val: dict | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.kind, "base": net.base, "base_ckpt": args.base_ckpt, "loss": args.loss, "context": net.context,
                "alpha": COLD_ALPHA, "epoch": epoch, "val": val, "args": vars(args),
                "state": net.trainable_state()}, path)


def load_checkpoint(path: str, rife_dir: str | None, device=None) -> Interpolator:
    """Rebuild a trained model from its checkpoint (used by `sms.evaluate run --method ckpt`)."""
    device = pick_device(device) if not isinstance(device, torch.device) else device
    ck = torch.load(path, map_location=device, weights_only=False)
    net = build_model(ck["model"], ck["base"], rife_dir, ck.get("base_ckpt"), device, ck.get("context", False))
    (net.flownet if ck["model"] == "rife" else net.refine).load_state_dict(ck["state"])
    return net.eval()


def make_predict(net: Interpolator, device):
    """The evaluator's signature, predict(I0_K, I1_K, t) -> (len(t), H, W) kelvin, for a torch model."""

    def predict(I0_K, I1_K, t, ctx_before_K=None, ctx_after_K=None):
        n = len(t)
        x0 = torch.from_numpy(((I0_K - OFFSET_K) / SCALE_K).astype(np.float32))[None, None].to(device)
        x1 = torch.from_numpy(((I1_K - OFFSET_K) / SCALE_K).astype(np.float32))[None, None].to(device)
        tt = torch.from_numpy(np.asarray(t, dtype=np.float32)).to(device)
        with torch.no_grad():
            ctx = {}
            if net.context:
                to = lambda a: torch.from_numpy(((a - OFFSET_K) / SCALE_K).astype(np.float32))[None, None].to(device)  # noqa: E731
                ctx = {"I_m1": to(np.nan_to_num(ctx_before_K, nan=OFFSET_K)).expand(n, -1, -1, -1),
                       "I_2": to(np.nan_to_num(ctx_after_K, nan=OFFSET_K)).expand(n, -1, -1, -1)}
            out = net(x0.expand(n, -1, -1, -1), x1.expand(n, -1, -1, -1), tt, **ctx)
        return (OFFSET_K + SCALE_K * out[:, 0].float().cpu().numpy()).astype(np.float32)

    predict.needs_context = net.context
    return predict


# ---------------------------------------------------------------- the loop
def validate(net, device, limit=None) -> dict:
    from .evaluate import evaluate_split

    net.eval()
    result = evaluate_split(make_predict(net, device), "validation", limit=limit, progress=False)
    net.train()
    return result["overall"]


def train(args) -> dict:
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    net = build_model(args.model, args.base, args.rife_dir, args.base_ckpt, device, args.context)

    data = StormWindows("train", target="random", augment=True, with_context=args.context, seed=args.seed,
                        require_context=args.context)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=0 if args.dry_run else args.workers, pin_memory=device.type == "cuda")
    params = net.trainable_parameters()
    lr = args.lr if args.lr else (2e-5 if args.model == "rife" else 2e-4)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    epochs = 1 if args.dry_run else args.epochs
    steps_per_epoch = 3 if args.dry_run else len(loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    run_dir, log_dir = REPO_ROOT / "runs" / args.run, reports_dir() / "train" / args.run
    print(f"{args.run}: {args.model} (base {args.base}) loss={args.loss} lr={lr:g} on {device}; "
          f"{len(data)} training samples, {steps_per_epoch} steps x {epochs} epochs; "
          f"{sum(p.numel() for p in params) / 1e6:.2f} M trainable parameters")

    log, best = [], (math.inf, None)
    if not args.dry_run and not args.skip_initial_eval:  # epoch 0 = the untrained starting point
        val = validate(net, device, args.eval_limit)
        log.append({"epoch": 0, "train_loss": "", **{k: val[k] for k in LOG_KEYS}})
        print(f"  epoch 0 (start): " + " ".join(f"{k}={val[k]:.3f}" for k in ("rapid_mae", "min_err", "edge_ratio")))
    net.train()
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        data.set_epoch(epoch)
        losses = []
        for step, batch in enumerate(loader):
            if step >= steps_per_epoch:
                break
            I0, I1 = batch["I0"].to(device), batch["I1"].to(device)
            target, valid, t = batch["target"].to(device), batch["target_valid"].to(device), batch["t"].to(device).view(-1)
            ctx = {k: batch[k].to(device) for k in ("I_m1", "I_2")} if args.context else {}
            pred = net(I0, I1, t, **ctx)
            if not pred.requires_grad:
                raise SystemExit("the model output carries no gradient: this RIFE version blocks training "
                                 "inside Model.inference; stop and report this")
            loss = interp_loss(pred, target, valid, args.loss)
            if not torch.isfinite(loss):
                raise SystemExit(f"loss became {loss.item()} at epoch {epoch} step {step}: training is unstable")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        row = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        if args.dry_run or epoch % args.eval_every == 0 or epoch == epochs:
            val = validate(net, device, 5 if args.dry_run else args.eval_limit)
            row |= {k: val[k] for k in LOG_KEYS}
            if val[SELECT_KEY] < best[0]:
                best = (val[SELECT_KEY], epoch)
                save_checkpoint(run_dir / "best.pt", net, args, epoch, val)
        save_checkpoint(run_dir / "last.pt", net, args, epoch, None)
        log.append(row)
        write_csv(log_dir / "log.csv", ["epoch", "train_loss", *LOG_KEYS],
                  [{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in log])
        msg = " ".join(f"{k}={row[k]:.3f}" for k in ("rapid_mae", "min_err", "edge_ratio") if k in row)
        print(f"  epoch {epoch}: loss {row['train_loss']:.5f} {msg} ({time.time() - t0:.0f} s)")

    summary = {"run": args.run, "best_epoch": best[1], "best_" + SELECT_KEY: best[0], "args": vars(args)}
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"done: best epoch {best[1]} ({SELECT_KEY} {best[0]:.3f}); checkpoints in {run_dir}")
    if args.dry_run:
        print("dry run passed: data, model, loss, backward, checkpoint and evaluation all work")
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run name: folder under runs/ and reports/train/")
    p.add_argument("--model", required=True, choices=["rife", "refine"])
    p.add_argument("--base", default="rife", choices=["rife", "blend"], help="for --model refine")
    p.add_argument("--base-ckpt", help="for --model refine --base rife: a fine-tuned RIFE best.pt")
    p.add_argument("--loss", required=True, choices=["l1", "cold", "tail"])
    p.add_argument("--rife-dir", default=str(REPO_ROOT.parent / "Practical-RIFE"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, help="default 2e-5 for rife, 2e-4 for refine")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-limit", type=int, help="score only N validation patches per check (faster)")
    p.add_argument("--skip-initial-eval", action="store_true")
    p.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--context", action="store_true", help="refinement also sees the frames 10 min before and after")
    p.add_argument("--dry-run", action="store_true", help="3 steps + a 5-patch evaluation, to test the setup")
    args = p.parse_args(argv)
    if args.model == "refine" and args.base == "blend":
        args.base_ckpt = None
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
