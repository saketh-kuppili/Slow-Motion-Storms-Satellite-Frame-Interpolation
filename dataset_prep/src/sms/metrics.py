"""Phase 5 evaluation: every score in the metric spec (the "Slow-Motion Storms: Metric Spec" doc).

All functions take brightness temperatures in kelvin and a validity mask of the TRUE frames, and are
plain numpy/scipy so baselines, RIFE and trained checkpoints are scored by the same code.
Sign rule everywhere: prediction minus truth, so a positive error means the prediction is too warm.

Per hidden frame:   image_metrics, rapid_change_mae, cold_core_metrics, detect_tops + match_tops
Per window:         temporal_difference_error, cooling_rate_error
Aggregation lives in evaluate.py.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

# ---------------------------------------------------------------- fixed numbers (spec: "Fixed numbers" table)
OFFSET_K, SCALE_K = 180.0, 140.0          # normalization; also the PSNR range
PSNR_RANGE_K = SCALE_K
SSIM_SIGMA, SSIM_TRUNCATE = 1.5, 3.5      # scikit-image's Gaussian SSIM (Wang et al.)
SSIM_K1, SSIM_K2 = 0.01, 0.03
RAPID_CHANGE_TOP_FRACTION = 0.10
STORM_K, STORM_MIN_PIXELS, STORM_MARGIN_PX = 235.0, 25, 3
COLD_AREA_K, COLD_AREA_MIN_PIXELS = 220.0, 10
RATIO_FLOOR = 1e-3                        # a ratio of 0 (core vanished) is floored before taking log2
TOP_CANDIDATE_K = 215.0                   # Bedka et al. (2010)
TOP_SPACING_PX = 7                        # ~15 km
RING_RADIUS_PX, RING_DIRECTIONS = 4, 16   # 2-km ABI setting
RING_MAX_K, RING_MIN_COUNT = 225.0, 5
TOP_CONTRAST_K = 6.5
TOP_MATCH_PX = 3.0                        # ~6 km

_EIGHT = np.ones((3, 3), bool)
_FOUR = ndimage.generate_binary_structure(2, 1)
_ANGLES = np.arange(RING_DIRECTIONS) * (2 * np.pi / RING_DIRECTIONS)
RING_OFFSETS = np.stack([np.rint(RING_RADIUS_PX * np.sin(_ANGLES)), np.rint(RING_RADIUS_PX * np.cos(_ANGLES))],
                        axis=1).astype(int)  # (16, 2) row, col offsets
_yy, _xx = np.mgrid[-TOP_SPACING_PX:TOP_SPACING_PX + 1, -TOP_SPACING_PX:TOP_SPACING_PX + 1]
SPACING_DISK = (_yy ** 2 + _xx ** 2) <= TOP_SPACING_PX ** 2


# ---------------------------------------------------------------- standard image metrics
def ssim(a_norm: np.ndarray, b_norm: np.ndarray) -> float:
    """Gaussian-window SSIM with data range 1, matching skimage.metrics.structural_similarity(
    gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1)."""
    a, b = a_norm.astype(np.float64), b_norm.astype(np.float64)
    f = lambda x: ndimage.gaussian_filter(x, SSIM_SIGMA, mode="reflect", truncate=SSIM_TRUNCATE)  # noqa: E731
    ua, ub = f(a), f(b)
    vaa, vbb, vab = f(a * a) - ua * ua, f(b * b) - ub * ub, f(a * b) - ua * ub
    c1, c2 = SSIM_K1 ** 2, SSIM_K2 ** 2
    s = ((2 * ua * ub + c1) * (2 * vab + c2)) / ((ua ** 2 + ub ** 2 + c1) * (vaa + vbb + c2))
    pad = int(SSIM_TRUNCATE * SSIM_SIGMA + 0.5)  # skimage crops the filter half-width from each border
    return float(s[pad:-pad, pad:-pad].mean())


def image_metrics(pred_K: np.ndarray, true_K: np.ndarray, valid: np.ndarray) -> dict:
    """MAE, RMSE (K), PSNR (dB, 140 K range) and SSIM (normalized frames) for one hidden frame."""
    d = (pred_K - true_K)[valid]
    if d.size == 0:
        return {"mae": math.nan, "rmse": math.nan, "psnr": math.nan, "ssim": math.nan}
    rmse = float(np.sqrt(np.mean(d ** 2)))
    fill = float(np.mean(true_K[valid]))  # invalid pixels get one neutral value so SSIM stays finite
    a = (np.where(valid, pred_K, fill) - OFFSET_K) / SCALE_K
    b = (np.where(valid, true_K, fill) - OFFSET_K) / SCALE_K
    return {"mae": float(np.mean(np.abs(d))), "rmse": rmse,
            "psnr": float(20 * np.log10(PSNR_RANGE_K / rmse)) if rmse > 0 else math.inf, "ssim": ssim(a, b)}


def rapid_change_mask(true_seq_K: np.ndarray, valid_seq: np.ndarray) -> np.ndarray:
    """Top 10% of pixels by their largest true one-minute change, max_k |T(k) - T(k-1)|, over the 11 frames."""
    ok = valid_seq.all(axis=0)
    change = np.max(np.abs(np.diff(true_seq_K, axis=0)), axis=0)
    if not ok.any():
        return ok
    cut = np.quantile(change[ok], 1.0 - RAPID_CHANGE_TOP_FRACTION)
    return ok & (change >= cut)


def rapid_change_mae(pred_K: np.ndarray, true_K: np.ndarray, mask: np.ndarray) -> float:
    return float(np.mean(np.abs(pred_K - true_K)[mask])) if mask.any() else math.nan


def temporal_difference_error(pred_seq_K: np.ndarray, true_seq_K: np.ndarray, valid_seq: np.ndarray,
                              times_min: np.ndarray) -> float:
    """Mean |predicted - true one-minute change| in K/min over the ten steps I0 -> I1.

    pred_seq_K holds all 11 frames, with the true I0 and I1 at its ends (they are the inputs)."""
    ok = valid_seq.all(axis=0)
    dt = np.diff(times_min)[:, None, None]
    dp, dtrue = np.diff(pred_seq_K, axis=0) / dt, np.diff(true_seq_K, axis=0) / dt
    return float(np.mean(np.abs(dp - dtrue)[:, ok])) if ok.any() else math.nan


# ---------------------------------------------------------------- storm object and idea 1
def storm_region(true_K: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """D(k): 8-connected groups of valid pixels below 235 K with >= 25 pixels, grown by 3 pixels."""
    cold = valid & (true_K < STORM_K)
    labels, n = ndimage.label(cold, structure=_EIGHT)
    if n == 0:
        return np.zeros_like(cold)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= STORM_MIN_PIXELS
    keep[0] = False
    objects = keep[labels]
    if not objects.any():
        return objects
    return ndimage.binary_dilation(objects, structure=_EIGHT, iterations=STORM_MARGIN_PX) & valid


def cold_edge(true_K: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """True pixels on the 220 K edge: below 220 K with a 4-neighbour at or above it, or the reverse."""
    below = valid & (true_K < COLD_AREA_K)
    above = valid & ~below
    return (below & ndimage.binary_dilation(above, structure=_FOUR)) | \
           (above & ndimage.binary_dilation(below, structure=_FOUR))


def gradient_magnitude(x_K: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(x_K.astype(np.float64))
    return np.hypot(gy, gx)


def cold_core_metrics(pred_K: np.ndarray, true_K: np.ndarray, valid: np.ndarray,
                      region: np.ndarray | None = None) -> dict:
    """Idea 1 for one hidden frame: min-temperature error, 1st-percentile error, cold-area and edge-sharpness ratios."""
    D = storm_region(true_K, valid) if region is None else region
    out = {"has_storm": bool(D.any()), "min_err": math.nan, "p01_err": math.nan,
           "cold_area_ratio": math.nan, "edge_ratio": math.nan, "cold_iou": math.nan}
    if D.any():
        out["min_err"] = float(pred_K[D].min() - true_K[D].min())
        out["p01_err"] = float(np.percentile(pred_K[D], 1) - np.percentile(true_K[D], 1))
    true_cold, pred_cold = valid & (true_K < COLD_AREA_K), valid & (pred_K < COLD_AREA_K)
    if (true_cold | pred_cold).any():  # cold IoU: overlap of the predicted and true areas below 220 K
        out["cold_iou"] = float(np.count_nonzero(true_cold & pred_cold) / np.count_nonzero(true_cold | pred_cold))
    n_true = int(np.count_nonzero(valid & (true_K < COLD_AREA_K)))
    if n_true >= COLD_AREA_MIN_PIXELS:
        out["cold_area_ratio"] = np.count_nonzero(valid & (pred_K < COLD_AREA_K)) / n_true
    edge = cold_edge(true_K, valid)
    if edge.any():
        g_true = gradient_magnitude(true_K)[edge].mean()
        if g_true > 0:
            out["edge_ratio"] = float(gradient_magnitude(pred_K)[edge].mean() / g_true)
    return out


def geometric_mean(ratios) -> float:
    """Mean of log2 then back, so 0.5 and 2 balance; NaNs skipped, zeros floored at RATIO_FLOOR."""
    r = np.asarray([x for x in ratios if x == x], dtype=float)  # drop NaN
    if r.size == 0:
        return math.nan
    return float(2 ** np.mean(np.log2(np.maximum(r, RATIO_FLOOR))))


# ---------------------------------------------------------------- idea 2: overshooting tops (simplified IRW-texture)
def detect_tops(bt_K: np.ndarray, valid: np.ndarray) -> list[dict]:
    """Overshooting-top centers, simplified from Bedka et al. (2010) (no tropopause check).

    1. candidates: valid pixels <= 215 K;
    2. candidates are sorted coldest first (ties: first in scan order), and one is processed only if no
       earlier candidate lies within 7 pixels, so each cold cluster yields at most one top;
    3. anvil ring: 16 directions at radius 4, pixels valid, in the image and <= 225 K, at least 5 of 16;
    4. a top if at least 6.5 K colder than the ring mean.
    """
    H, W = bt_K.shape
    cand = valid & (bt_K <= TOP_CANDIDATE_K)
    if not cand.any():
        return []
    # A tiny scan-order offset makes every candidate's value unique, so "no earlier candidate within
    # 7 pixels" becomes "the minimum of its disk" (temperatures come in ~0.03 K steps, ties are common).
    tiebreak = np.arange(H * W, dtype=np.float64).reshape(H, W) * 1e-9
    field = np.where(cand, bt_K.astype(np.float64) + tiebreak, np.inf)
    local_min = ndimage.minimum_filter(field, footprint=SPACING_DISK, mode="constant", cval=np.inf)
    tops = []
    for r, c in zip(*np.nonzero(cand & (field <= local_min))):
        rr, cc = r + RING_OFFSETS[:, 0], c + RING_OFFSETS[:, 1]
        inside = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        rr, cc = rr[inside], cc[inside]
        ring = bt_K[rr, cc][valid[rr, cc] & (bt_K[rr, cc] <= RING_MAX_K)]
        if ring.size >= RING_MIN_COUNT and bt_K[r, c] <= ring.mean() - TOP_CONTRAST_K:
            tops.append({"row": int(r), "col": int(c), "bt_K": float(bt_K[r, c]), "anvil_K": float(ring.mean())})
    return tops


def match_tops(pred_tops: list[dict], true_tops: list[dict], max_px: float = TOP_MATCH_PX) -> dict:
    """One-to-one matching, closest pairs first, within max_px: hits (tp), false alarms (fp), misses (fn)."""
    if not pred_tops or not true_tops:
        return {"tp": 0, "fp": len(pred_tops), "fn": len(true_tops)}
    p = np.array([[t["row"], t["col"]] for t in pred_tops], float)
    q = np.array([[t["row"], t["col"]] for t in true_tops], float)
    d = np.hypot(p[:, None, 0] - q[None, :, 0], p[:, None, 1] - q[None, :, 1])
    used_p, used_q, tp = set(), set(), 0
    for i, j in zip(*np.unravel_index(np.argsort(d, axis=None), d.shape)):
        if d[i, j] > max_px:
            break
        if i not in used_p and j not in used_q:
            used_p.add(i)
            used_q.add(j)
            tp += 1
    return {"tp": tp, "fp": len(pred_tops) - tp, "fn": len(true_tops) - tp}


def precision_recall_f1(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else math.nan
    r = tp / (tp + fn) if tp + fn else math.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else math.nan
    return {"precision": p, "recall": r, "f1": f1}


# ---------------------------------------------------------------- idea 2: cooling rate
def min_temperature_curve(seq_K: np.ndarray, regions: list[np.ndarray]) -> np.ndarray:
    """m(k): minimum temperature inside each frame's region (NaN where a frame has no region)."""
    return np.array([seq_K[k][R].min() if R.any() else math.nan for k, R in enumerate(regions)])


def cooling_slope(m_K: np.ndarray, times_min: np.ndarray) -> float:
    """Least-squares slope of m against time in K/min; negative means the top is cooling."""
    ok = np.isfinite(m_K)
    if ok.sum() < 3:
        return math.nan
    return float(np.polyfit(times_min[ok], m_K[ok], 1)[0])


def peak_cooling_rate(m_K: np.ndarray, times_min: np.ndarray) -> float:
    """Fastest one-minute cooling between hidden frames: the most negative (m(k) - m(k-1)) / dt for k = 2..n-1.

    The first and last steps are left out. They join a prediction to the true endpoints, so a method that
    warms every hidden core would show a fake "burst" when its curve snaps back to the true I1.
    """
    m_K, times_min = m_K[1:-1], times_min[1:-1]
    rates = np.diff(m_K) / np.diff(times_min)
    rates = rates[np.isfinite(rates)]
    return float(rates.min()) if rates.size else math.nan


def cooling_rate_error(pred_seq_K: np.ndarray, true_seq_K: np.ndarray, regions: list[np.ndarray],
                       times_min: np.ndarray) -> dict:
    """Cooling scores for one window; pred_seq_K has the true I0 and I1 at its ends.

    cooling_err   10-minute slope, predicted minus true (K/min)
    curve_err     mean |m_pred(k) - m_true(k)| over the hidden frames (K)
    peak_cool_err fastest one-minute cooling between hidden frames, predicted minus true (K/min);
                  positive = a real burst was smoothed away, negative = a fake burst was invented
    The slope alone cannot separate methods: any curve through the true endpoints gets it nearly right.
    """
    m_true = min_temperature_curve(true_seq_K, regions)
    m_pred = min_temperature_curve(pred_seq_K, regions)
    s_true, s_pred = cooling_slope(m_true, times_min), cooling_slope(m_pred, times_min)
    hidden = np.abs(m_pred[1:-1] - m_true[1:-1])
    hidden = hidden[np.isfinite(hidden)]
    p_true, p_pred = peak_cooling_rate(m_true, times_min), peak_cooling_rate(m_pred, times_min)
    return {"cooling_true": s_true, "cooling_pred": s_pred, "cooling_err": s_pred - s_true,
            "curve_err": float(hidden.mean()) if hidden.size else math.nan,
            "peak_cool_true": p_true, "peak_cool_err": p_pred - p_true,
            "m_true": m_true, "m_pred": m_pred}
