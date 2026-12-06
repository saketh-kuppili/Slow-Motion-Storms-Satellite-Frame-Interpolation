"""Phase 5 baselines: linear blending and optical-flow interpolation (no learning, no training data).

Every method in the project has the same signature, so evaluate.py can score them all alike:

    predict(I0_K, I1_K, t) -> (len(t), H, W) kelvin
    I0_K, I1_K: (H, W) brightness temperature in K; t: the real normalized times of the hidden frames.
"""

from __future__ import annotations

import cv2
import numpy as np

# Fixed before any result (spec rule): OpenCV's usual Farneback settings.
FARNEBACK = {"pyr_scale": 0.5, "levels": 3, "winsize": 15, "iterations": 3, "poly_n": 5, "poly_sigma": 1.2,
             "flags": 0}
BYTE_RANGE_K = (180.0, 320.0)  # Farneback needs 8-bit images; same span as the normalization


def linear_blend(I0_K: np.ndarray, I1_K: np.ndarray, t) -> np.ndarray:
    """I(t) = (1 - t) I0 + t I1: a cross-fade with no motion."""
    t = np.asarray(t, dtype=np.float64)[:, None, None]
    return ((1 - t) * I0_K[None] + t * I1_K[None]).astype(np.float32)


def to_bytes(x_K: np.ndarray) -> np.ndarray:
    lo, hi = BYTE_RANGE_K
    return np.clip(np.rint((x_K - lo) / (hi - lo) * 255.0), 0, 255).astype(np.uint8)


def farneback_flow(a_K: np.ndarray, b_K: np.ndarray) -> np.ndarray:
    """Dense flow (H, W, 2) in pixels, (dx, dy), such that a(y, x) ~ b(y + dy, x + dx)."""
    return cv2.calcOpticalFlowFarneback(to_bytes(a_K), to_bytes(b_K), None, **FARNEBACK)


def backward_warp(img_K: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Sample img at (x + dx, y + dy) for every output pixel (bilinear, edges replicated)."""
    H, W = img_K.shape
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(img_K.astype(np.float32), xx + flow[..., 0].astype(np.float32),
                     yy + flow[..., 1].astype(np.float32), interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def optical_flow_interp(I0_K: np.ndarray, I1_K: np.ndarray, t) -> np.ndarray:
    """Flow-based interpolation: flows both ways, then warp each endpoint to time t and blend.

    The flows from the unknown frame back to the endpoints use the linear-motion approximation of
    Super SloMo (Jiang et al., 2018): F_t0 = -(1 - t) t F01 + t^2 F10, F_t1 = (1 - t)^2 F01 - t (1 - t) F10.
    """
    F01, F10 = farneback_flow(I0_K, I1_K), farneback_flow(I1_K, I0_K)
    out = []
    for tk in np.asarray(t, dtype=np.float64):
        Ft0 = -(1 - tk) * tk * F01 + tk * tk * F10
        Ft1 = (1 - tk) ** 2 * F01 - tk * (1 - tk) * F10
        out.append((1 - tk) * backward_warp(I0_K, Ft0) + tk * backward_warp(I1_K, Ft1))
    return np.stack(out).astype(np.float32)
