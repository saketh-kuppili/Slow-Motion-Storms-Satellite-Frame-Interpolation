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


def _to_tensor(x_K: np.ndarray, device):
    import torch

    x = (x_K.astype(np.float32) - OFFSET_K) / SCALE_K
    return torch.from_numpy(x)[None, None].repeat(1, 3, 1, 1).to(device)  # (1, 3, H, W)


def rife_interp(model, I0_K: np.ndarray, I1_K: np.ndarray, t, scale: float = 1.0) -> np.ndarray:
    """RIFE's frame at each real time t, in kelvin: (len(t), H, W)."""
    import torch
    import torch.nn.functional as F

    device = _model_device(model)
    H, W = I0_K.shape
    ph, pw = -H % PAD_MULTIPLE, -W % PAD_MULTIPLE
    img0, img1 = _to_tensor(I0_K, device), _to_tensor(I1_K, device)
    if ph or pw:  # replicate the edge pixels rather than padding with zeros (0 would read as 180 K)
        img0, img1 = F.pad(img0, (0, pw, 0, ph), mode="replicate"), F.pad(img1, (0, pw, 0, ph), mode="replicate")
    out = []
    with torch.no_grad():
        for tk in np.asarray(t, dtype=np.float64):
            mid = model.inference(img0, img1, float(tk), scale)
            out.append(mid[0, :, :H, :W].mean(dim=0).float().cpu().numpy())
    return (OFFSET_K + SCALE_K * np.stack(out)).astype(np.float32)
