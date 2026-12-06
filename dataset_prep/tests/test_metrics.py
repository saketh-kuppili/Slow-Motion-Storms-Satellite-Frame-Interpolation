"""Tests for sms.metrics, sms.baselines and sms.evaluate on synthetic storms with known answers."""

import math

import numpy as np
import pytest
from scipy import ndimage

from sms import metrics as M
from sms.baselines import linear_blend, optical_flow_interp
from sms.evaluate import aggregate, evaluate_patch


def storm(H=64, W=64, core_K=200.0, anvil_K=222.0, background_K=285.0, core_r=3, anvil_r=18, cy=None, cx=None):
    """Warm background, a broad cold anvil, and a small, much colder core: a storm with one overshooting top."""
    cy, cx = H // 2 if cy is None else cy, W // 2 if cx is None else cx
    yy, xx = np.mgrid[:H, :W]
    d2 = (yy - cy) ** 2 + (xx - cx) ** 2
    bt = np.full((H, W), background_K)
    bt[d2 <= anvil_r ** 2] = anvil_K
    bt[d2 <= core_r ** 2] = core_K
    return bt


def ok(shape):
    return np.ones(shape, bool)


# ---------------------------------------------------------------- image metrics
def test_ssim_matches_scikit_image():
    skm = pytest.importorskip("skimage.metrics")
    rng = np.random.default_rng(0)
    a = rng.random((64, 64))
    b = np.clip(a + 0.1 * rng.standard_normal((64, 64)), 0, 1)
    ref = skm.structural_similarity(a, b, data_range=1.0, gaussian_weights=True, sigma=1.5,
                                    use_sample_covariance=False)
    assert M.ssim(a, b) == pytest.approx(ref, abs=1e-6)


def test_perfect_prediction_scores():
    x = storm()
    m = M.image_metrics(x, x, ok(x.shape))
    assert m["mae"] == 0 and m["rmse"] == 0 and math.isinf(m["psnr"]) and m["ssim"] == pytest.approx(1.0)


def test_psnr_uses_140K_range():
    x = storm()
    m = M.image_metrics(x + 1.4, x, ok(x.shape))  # RMSE = 1.4 K -> 20 log10(100) = 40 dB
    assert m["mae"] == pytest.approx(1.4) and m["psnr"] == pytest.approx(40.0)


def test_rapid_change_mask_is_top_ten_percent():
    rng = np.random.default_rng(1)
    seq = rng.normal(250, 5, (11, 50, 50))
    mask = M.rapid_change_mask(seq, ok(seq.shape))
    assert 0.09 <= mask.mean() <= 0.11


def test_temporal_difference_error():
    seq = np.stack([storm() + k for k in range(11)])  # warms 1 K per minute
    t_min = np.arange(11.0)
    assert M.temporal_difference_error(seq, seq, ok(seq.shape), t_min) == 0.0
    frozen = seq.copy()
    frozen[1:10] = seq[0]  # hidden frames stuck at I0, then a 10 K jump at the end
    assert M.temporal_difference_error(frozen, seq, ok(seq.shape), t_min) > 0.5


# ---------------------------------------------------------------- storm object and idea 1
def test_storm_region_ignores_small_specks():
    x = np.full((64, 64), 285.0)
    x[5:9, 5:9] = 200.0      # 16 pixels: too small
    x[30:40, 30:40] = 220.0  # 100 pixels: a storm
    D = M.storm_region(x, ok(x.shape))
    assert not D[6, 6] and D[35, 35] and D[29 - 2, 35]  # grown by up to 3 pixels
    assert not D[29 - 4, 35]


def test_blurring_a_cold_core_warms_shrinks_and_softens_it():
    """The spec's required unit test."""
    true = storm(anvil_K=285.0, core_K=200.0, core_r=6)  # sharp cold disk, no anvil
    blurred = ndimage.gaussian_filter(true, 2.0)
    cc = M.cold_core_metrics(blurred, true, ok(true.shape))
    assert cc["min_err"] > 0 and cc["p01_err"] > 0
    assert cc["cold_area_ratio"] < 1 and cc["edge_ratio"] < 1


def test_identical_prediction_has_neutral_cold_core_scores():
    x = storm()
    cc = M.cold_core_metrics(x, x, ok(x.shape))
    assert cc["min_err"] == 0 and cc["p01_err"] == 0 and cc["cold_area_ratio"] == 1 and cc["edge_ratio"] == 1


def test_too_cold_prediction_has_negative_error():
    x = storm()
    assert M.cold_core_metrics(x - 3.0, x, ok(x.shape))["min_err"] == pytest.approx(-3.0)


def test_geometric_mean_balances_halves_and_doubles():
    assert M.geometric_mean([0.5, 2.0]) == pytest.approx(1.0)
    assert M.geometric_mean([math.nan, 4.0]) == pytest.approx(4.0)
    assert M.geometric_mean([0.0, 1.0]) == pytest.approx(math.sqrt(M.RATIO_FLOOR))
    assert math.isnan(M.geometric_mean([]))


# ---------------------------------------------------------------- idea 2: tops
def test_detector_finds_an_overshooting_top():
    x = storm()
    x[32, 32] = 198.0  # the coldest pixel of the core
    tops = M.detect_tops(x, ok((64, 64)))
    assert len(tops) == 1 and (tops[0]["row"], tops[0]["col"]) == (32, 32)
    assert tops[0]["anvil_K"] == pytest.approx(222.0)


def test_no_top_on_a_flat_anvil_or_a_warm_anvil():
    assert M.detect_tops(storm(core_K=222.0), ok((64, 64))) == []                     # no contrast
    assert M.detect_tops(storm(core_K=219.0, anvil_K=222.0), ok((64, 64))) == []      # not <= 215 K
    assert M.detect_tops(storm(core_K=210.0, anvil_K=230.0), ok((64, 64))) == []      # anvil warmer than 225 K
    assert M.detect_tops(storm(core_K=212.0, anvil_K=217.0), ok((64, 64))) == []      # only 5 K colder


def test_a_flat_cold_core_gives_one_top_not_many():
    tops = M.detect_tops(storm(core_r=3), ok((64, 64)))  # ~29 pixels all exactly 200 K
    assert len(tops) == 1


def test_two_far_apart_tops_are_both_found():
    x = storm(W=96, anvil_r=40, cx=48, core_K=222.0)  # anvil only, then two tops
    x[32, 30], x[32, 66] = 198.0, 199.0
    assert len(M.detect_tops(x, ok(x.shape))) == 2


def test_two_tops_closer_than_seven_pixels_count_once():
    x = storm(core_r=1)
    x[32, 36] = 199.0  # a second cold pixel 4 pixels away, slightly colder
    tops = M.detect_tops(x, ok(x.shape))
    assert len(tops) == 1 and tops[0]["col"] == 36


def test_matching_is_one_to_one_within_three_pixels():
    t = lambda r, c: {"row": r, "col": c}  # noqa: E731
    assert M.match_tops([t(10, 10), t(10, 11)], [t(10, 12)]) == {"tp": 1, "fp": 1, "fn": 0}
    assert M.match_tops([t(10, 10)], [t(10, 14)]) == {"tp": 0, "fp": 1, "fn": 1}
    assert M.match_tops([], [t(1, 1)]) == {"tp": 0, "fp": 0, "fn": 1}
    prf = M.precision_recall_f1(3, 1, 2)
    assert prf["precision"] == 0.75 and prf["recall"] == 0.6 and prf["f1"] == pytest.approx(6 / 9)


# ---------------------------------------------------------------- idea 2: cooling
def test_cooling_slope_sign_and_error():
    true = np.stack([storm(core_K=205.0 - 0.5 * k) for k in range(11)])  # cools 0.5 K per minute
    t_min = np.arange(11.0)
    regions = [M.storm_region(true[k], ok(true[k].shape)) for k in range(11)]
    blend = true.copy()
    blend[1:10] = linear_blend(true[0], true[10], np.arange(1, 10) / 10)
    c = M.cooling_rate_error(true, true, regions, t_min)
    assert c["cooling_true"] == pytest.approx(-0.5) and c["cooling_err"] == pytest.approx(0.0, abs=1e-9)
    stuck = true.copy()
    stuck[1:10] = true[0]  # hidden frames never cool
    assert M.cooling_rate_error(stuck, true, regions, t_min)["cooling_err"] > 0


def test_curve_and_peak_cooling_catch_what_the_slope_misses():
    """A burst of cooling in the middle: a straight blend gets the slope roughly right but misses the burst."""
    cores = [205.0] * 4 + [199.0] * 7                      # a 6 K drop between minutes 3 and 4, then steady
    true = np.stack([storm(core_K=c) for c in cores])
    t_min = np.arange(11.0)
    regions = [M.storm_region(true[k], ok(true[k].shape)) for k in range(11)]
    blend = true.copy()
    blend[1:10] = linear_blend(true[0], true[10], np.arange(1, 10) / 10)
    c = M.cooling_rate_error(blend, true, regions, t_min)
    assert c["peak_cool_true"] == pytest.approx(-6.0)
    assert c["peak_cool_err"] == pytest.approx(5.4, abs=1e-4)  # the blend cools only 0.6 K per minute
    assert c["curve_err"] > 1.0
    warm = true.copy()
    warm[1:10] += 2.0  # a constant warm bias in every hidden frame is not a cooling burst
    assert M.cooling_rate_error(warm, true, regions, t_min)["peak_cool_err"] == pytest.approx(0.0, abs=1e-9)
    perfect = M.cooling_rate_error(true, true, regions, t_min)
    assert perfect["curve_err"] == 0 and perfect["peak_cool_err"] == 0


# ---------------------------------------------------------------- baselines
def test_linear_blend_endpoints_and_middle():
    a, b = np.full((4, 4), 200.0), np.full((4, 4), 220.0)
    out = linear_blend(a, b, [0.0, 0.5, 1.0])
    assert out.shape == (3, 4, 4) and out[1, 0, 0] == pytest.approx(210.0) and out[2, 0, 0] == pytest.approx(220.0)


def test_optical_flow_follows_a_moving_storm_better_than_blending():
    I0, I1 = storm(core_r=4, anvil_r=10, cx=26), storm(core_r=4, anvil_r=10, cx=36)  # moves 10 px right
    mid_true = storm(core_r=4, anvil_r=10, cx=31)
    flow_mid = optical_flow_interp(I0, I1, [0.5])[0]
    blend_mid = linear_blend(I0, I1, [0.5])[0]
    err = lambda p: np.abs(p - mid_true).mean()  # noqa: E731
    assert err(flow_mid) < 0.6 * err(blend_mid)
    assert M.cold_core_metrics(flow_mid, mid_true, ok(I0.shape))["min_err"] < \
           M.cold_core_metrics(blend_mid, mid_true, ok(I0.shape))["min_err"]


# ---------------------------------------------------------------- evaluator
def _window(n=10):
    seq = np.stack([storm(core_K=205.0 - 0.4 * k, cx=28 + k // 2) for k in range(n + 1)])
    return seq, ok(seq.shape), np.linspace(0, 1, n + 1)


def test_evaluate_patch_perfect_and_blend():
    seq, valid, t = _window()
    frames, patch = evaluate_patch(seq, valid, seq[1:10], t, 600.0, storm=True)
    assert len(frames) == 9 and all(f["mae"] == 0 and f["min_err"] == 0 for f in frames)
    assert all(f["fp"] == 0 and f["fn"] == 0 and f["tp"] == f["n_true_tops"] for f in frames)
    assert patch["td_error"] == 0 and patch["cooling_err"] == pytest.approx(0, abs=1e-9)
    assert patch["curve_err"] == 0 and patch["peak_cool_err"] == 0
    frames_b, _ = evaluate_patch(seq, valid, linear_blend(seq[0], seq[10], t[1:10]), t, 600.0, storm=True)
    assert np.mean([f["mae"] for f in frames_b]) > 0
    with pytest.raises(ValueError):
        evaluate_patch(seq, valid, seq[1:5], t, 600.0, storm=True)


def test_aggregate_weights_each_event_equally():
    seq, valid, t = _window()
    frames, patches = [], []
    plan = [("E1", "w1", 0.0), ("E2", "w2", 2.0), ("E2", "w3", 2.0), ("E2", "w4", 2.0)]  # E2 has 3x the windows
    for e, w, err in plan:
        fr, pr = evaluate_patch(seq, valid, seq[1:10] + err, t, 600.0, storm=True)
        ids = {"event_id": e, "window_id": w, "patch_id": w + "_p0", "kind": "cold_centred"}
        frames += [ids | f for f in fr]
        patches.append(ids | pr)
    agg = aggregate(frames, patches)
    assert agg["overall"]["mae"] == pytest.approx(1.0)  # mean of E1 (0 K) and E2 (2 K), not 1.5
    assert agg["overall"]["n_events"] == 2 and len(agg["per_k"]) == 9
    e1 = next(r for r in agg["events"] if r["event_id"] == "E1")
    assert e1["f1"] == 1.0
