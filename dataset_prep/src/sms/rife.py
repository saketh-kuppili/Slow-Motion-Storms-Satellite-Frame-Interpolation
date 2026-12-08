"""Zero-shot RIFE: the pretrained Practical-RIFE v4 model, used on infrared frames without any training.

Setup (once):
    git clone https://github.com/hzwer/Practical-RIFE ../Practical-RIFE
    download a v4.x model from that repo's README, unzip it, and put its files in ../Practical-RIFE/train_log/
    (train_log/ must then hold flownet.pkl, IFNet_HDv3.py and RIFE_HDv3.py)

Use:
    from sms.rife import load_rife, rife_interp
    model = load_rife("../Practical-RIFE")
    frames_K = rife_interp(model, I0_K, I1_K, t)     # same signature as the baselines

RIFE was trained on RGB video in [0, 1]. Infrared frames are mapped to [0, 1] with the dataset's own
normalization, x = (T - 180) / 140, copied into 3 channels, and the 3 output channels are averaged back.
Values outside [0, 1] are passed through unclipped, so storm tops colder than 180 K are not cut off.
"""

from __future__ import annotations

import os
import sys

import numpy as np

from .metrics import OFFSET_K, SCALE_K

PAD_MULTIPLE = 128  # Practical-RIFE's inference script pads to a multiple of 128 at scale 1


def load_rife(rife_dir: str, device: str | None = None):
    """Load Practical-RIFE's pretrained model from a cloned repo with its weights in train_log/.

    device: None keeps RIFE's own choice (CUDA if present, else CPU); "mps" uses an Apple-silicon GPU.
    """
    import torch  # noqa: F401  (fail early with a clear message if torch is missing)

    rife_dir = os.path.abspath(rife_dir)
    if not os.path.exists(os.path.join(rife_dir, "train_log", "flownet.pkl")):
        raise FileNotFoundError(f"no train_log/flownet.pkl under {rife_dir}; see the setup notes in sms/rife.py")
    if rife_dir not in sys.path:
        sys.path.insert(0, rife_dir)  # RIFE's own files import train_log.* and model.* from the repo root
    from train_log.RIFE_HDv3 import Model

    model = Model()
    if not hasattr(model, "version"):
        model.version = 0
    model.load_model(os.path.join(rife_dir, "train_log"), -1)
    model.eval()
    model.device()
    if device:
        model.flownet.to(device)
    return model


def _model_device(model):
    return next(model.flownet.parameters()).device


def rife_forward(model, I0, I1, t):
    """RIFE on normalized single-channel batches, differentiable (used for fine-tuning and inference).

    I0, I1: (B, 1, H, W) tensors, x = (T - 180) / 140; t: (B,) real normalized times. Returns (B, 1, H, W).
    The frames are copied into RIFE's 3 input channels and its 3 output channels averaged back; edges
    are padded by replication to a multiple of 128 (zero padding would read as 180 K).

    RIFE is called once per sample with a plain float time, exactly as RIFE's own scripts do. Passing a
    batch of times as one tensor gave different frames (max difference 0.028, about 4 K, on v4.25), so
    that shortcut is not used anywhere.
    """
    import torch
    import torch.nn.functional as F

    H, W = I0.shape[-2:]
    ph, pw = -H % PAD_MULTIPLE, -W % PAD_MULTIPLE
    img0, img1 = I0.repeat(1, 3, 1, 1), I1.repeat(1, 3, 1, 1)
    if ph or pw:
        img0 = F.pad(img0, (0, pw, 0, ph), mode="replicate")
        img1 = F.pad(img1, (0, pw, 0, ph), mode="replicate")
    mid = torch.cat([model.inference(img0[i:i + 1], img1[i:i + 1], float(t[i]), 1.0) for i in range(len(t))])
    return mid[:, :, :H, :W].mean(dim=1, keepdim=True)


def rife_interp(model, I0_K: np.ndarray, I1_K: np.ndarray, t, scale: float = 1.0) -> np.ndarray:
    """RIFE's frame at each real time t, in kelvin: (len(t), H, W)."""
    import torch

    device = _model_device(model)
    t = np.asarray(t, dtype=np.float32)
    x0 = torch.from_numpy((I0_K.astype(np.float32) - OFFSET_K) / SCALE_K)[None, None].to(device)
    x1 = torch.from_numpy((I1_K.astype(np.float32) - OFFSET_K) / SCALE_K)[None, None].to(device)
    n = len(t)
    with torch.no_grad():
        out = rife_forward(model, x0.expand(n, -1, -1, -1), x1.expand(n, -1, -1, -1), torch.from_numpy(t).to(device))
    return (OFFSET_K + SCALE_K * out[:, 0].float().cpu().numpy()).astype(np.float32)


def rife_parts(model, x0, x1, tk: float):
    """RIFE's two warped inputs and blend mask for one time, all (1, 1, H, W), normalized, plus its output.

    The flow network's outputs are captured with a forward hook during Model.inference, and the inputs are
    rewarped with RIFE's own warp function. recon_err is how far mask-blending the rewarped frames is from
    RIFE's own output: near 0 means the mask and warps are the whole story.
    """
    import torch
    import torch.nn.functional as F
    from model.warplayer import warp

    H, W = x0.shape[-2:]
    pad = (0, -W % PAD_MULTIPLE, 0, -H % PAD_MULTIPLE)
    img0, img1 = F.pad(x0.repeat(1, 3, 1, 1), pad, mode="replicate"), F.pad(x1.repeat(1, 3, 1, 1), pad, mode="replicate")
    captured = {}
    hook = model.flownet.register_forward_hook(lambda mod, inp, out: captured.update(out=out))
    try:
        out = model.inference(img0, img1, float(tk), 1.0)
    finally:
        hook.remove()
    flow_list, mask = captured["out"][0], captured["out"][1]
    flow = flow_list[-1]
    w0, w1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
    crop = lambda a: a[:, :, :H, :W].mean(dim=1, keepdim=True)  # noqa: E731
    # Versions differ in whether the returned mask is already a probability or still a logit: keep the
    # reading that rebuilds RIFE's own output.
    recon = {}
    for M in (mask.clamp(0, 1), torch.sigmoid(mask)):
        recon[float((crop(w0 * M + w1 * (1 - M)) - crop(out)).abs().max())] = M
    recon_err = min(recon)
    return crop(w0), crop(w1), recon[recon_err][:, :1, :H, :W], crop(out), recon_err


def cold_wins_mask(M, I0w_K, I1w_K, tau: float):
    """M' = M e^(-I0w/tau) / (M e^(-I0w/tau) + (1 - M) e^(-I1w/tau)), computed in log space.

    Where the warped frames disagree, the colder one wins: a cold cloud top sits higher and hides what is
    below it. Large tau gives back M; small tau picks the colder frame outright.
    """
    import torch

    M = M.clamp(1e-6, 1 - 1e-6)
    return torch.sigmoid(torch.log(M) - torch.log1p(-M) - (I0w_K - I1w_K) / tau)


def coldwins_interp(model, I0_K: np.ndarray, I1_K: np.ndarray, t, tau: float) -> np.ndarray:
    """RIFE with the cold-wins mask, in kelvin: (len(t), H, W)."""
    import torch

    device = _model_device(model)
    x0 = torch.from_numpy((I0_K.astype(np.float32) - OFFSET_K) / SCALE_K)[None, None].to(device)
    x1 = torch.from_numpy((I1_K.astype(np.float32) - OFFSET_K) / SCALE_K)[None, None].to(device)
    out = []
    with torch.no_grad():
        for tk in np.asarray(t, dtype=np.float64):
            w0, w1, M, _, _ = rife_parts(model, x0, x1, tk)
            K0, K1 = OFFSET_K + SCALE_K * w0, OFFSET_K + SCALE_K * w1
            Mp = cold_wins_mask(M, K0, K1, tau)
            out.append((Mp * K0 + (1 - Mp) * K1)[0, 0].float().cpu().numpy())
    return np.stack(out).astype(np.float32)
