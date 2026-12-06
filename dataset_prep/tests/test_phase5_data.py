"""Tests for scripts/check_cold_cores.py and sms.torch_data.build_example (synthetic data, no network)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from sms.dataset import denormalize
from sms.torch_data import augment_arrays, build_example, normalize_frames

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_cold_cores", ROOT / "scripts" / "check_cold_cores.py")
ccc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ccc)

OFFSET, SCALE = 180.0, 140.0


def _storm(H=32, W=32, core_K=205.0, background_K=280.0, radius=4):
    """A warm background with one round cold core in the middle."""
    yy, xx = np.mgrid[:H, :W]
    bt = np.full((H, W), background_K)
    bt[(yy - H // 2) ** 2 + (xx - W // 2) ** 2 <= radius ** 2] = core_K
    return bt


# ---------------------------------------------------------------- cold-core check
def test_frame_stats_ignores_invalid_pixels():
    bt = _storm()
    valid = np.ones_like(bt, bool)
    bt[0, 0], valid[0, 0] = 150.0, False  # a bad pixel colder than the core, masked out
    s = ccc.frame_stats(bt, valid)
    assert s["min_K"] == pytest.approx(205.0)
    assert s["n_below_210"] > ccc.MIN_DEEP_PIXELS
    assert 0 < s["cold220_fraction"] < 0.1


def test_frame_stats_all_invalid():
    s = ccc.frame_stats(_storm(), np.zeros((32, 32), bool))
    assert s["n_valid"] == 0 and np.isnan(s["min_K"])


def test_single_cold_pixel_is_not_a_deep_frame():
    bt = np.full((32, 32), 280.0)
    bt[5, 5] = 200.0  # one noisy pixel
    frames = [ccc.frame_stats(bt, np.ones_like(bt, bool))] * 10
    assert ccc.event_summary(frames)["strong_cold_core"] is False


def test_event_summary_strong_and_weak():
    deep = ccc.frame_stats(_storm(core_K=205.0), np.ones((32, 32), bool))
    warm = ccc.frame_stats(_storm(core_K=225.0), np.ones((32, 32), bool))
    assert ccc.event_summary([deep] * 6 + [warm] * 4)["strong_cold_core"] is True
    s = ccc.event_summary([deep] * 3 + [warm] * 7)
    assert s["strong_cold_core"] is False and s["fraction_deep_frames"] == pytest.approx(0.3)
    assert s["min_K"] == pytest.approx(205.0)


# ---------------------------------------------------------------- torch sample builder
def _window(n=10, H=16, W=16):
    bt = np.stack([_storm(H, W, core_K=230.0 - k) for k in range(n + 1)])  # core cools 1 K per minute
    valid = np.ones_like(bt, bool)
    t = np.linspace(0, 1, n + 1) + np.r_[0, np.full(n - 1, 0.003), 0]  # real times are slightly off-grid
    return bt, valid, t


def test_all_targets_shapes_and_round_trip():
    bt, valid, t = _window()
    ex = build_example(bt, valid, t, offset_K=OFFSET, scale_K=SCALE, target="all")
    assert ex["I0"].shape == (1, 16, 16) and ex["targets"].shape == (9, 1, 16, 16)
    assert ex["t"].shape == (9,) and ex["t"][0] == pytest.approx(t[1])
    assert list(ex["k"]) == list(range(1, 10))
    assert ex["I0"].dtype == np.float32
    np.testing.assert_allclose(denormalize(ex["targets"][:, 0], OFFSET, SCALE), bt[1:10], atol=1e-4)
    np.testing.assert_allclose(denormalize(ex["I1"][0], OFFSET, SCALE), bt[10], atol=1e-4)


def test_random_target_matches_its_time():
    bt, valid, t = _window()
    for seed in range(20):
        ex = build_example(bt, valid, t, offset_K=OFFSET, scale_K=SCALE, target="random",
                           rng=np.random.default_rng(seed))
        k = int(ex["k"])
        assert 1 <= k <= 9
        assert ex["t"][0] == pytest.approx(t[k])
        np.testing.assert_allclose(denormalize(ex["target"][0], OFFSET, SCALE), bt[k], atol=1e-4)


def test_invalid_pixels_are_zero_and_masked():
    bt, valid, t = _window()
    bt[3, 2, 2], valid[3, 2, 2] = np.nan, False
    ex = build_example(bt, valid, t, offset_K=OFFSET, scale_K=SCALE)
    assert np.isfinite(ex["targets"]).all()
    assert ex["targets"][2, 0, 2, 2] == 0.0 and not ex["targets_valid"][2, 0, 2, 2]


def test_context_present_and_absent():
    bt, valid, t = _window()
    before = (_storm(16, 16, core_K=240.0), np.ones((16, 16), bool), -1.004)
    ex = build_example(bt, valid, t, offset_K=OFFSET, scale_K=SCALE, ctx_before=before, ctx_after=None)
    assert ex["has_I_m1"] is True and ex["t_I_m1"] == pytest.approx(-1.004)
    assert ex["has_I_2"] is False and not ex["I_2_valid"].any() and (ex["I_2"] == 0).all()


def test_augmentation_moves_every_image_the_same_way():
    bt, valid, t = _window()
    bt[:, 1, 3] = 190.0  # an off-centre marker pixel in every frame
    for seed in range(8):
        ex = build_example(bt, valid, t, offset_K=OFFSET, scale_K=SCALE, rng=np.random.default_rng(seed), augment=True)
        marker = (190.0 - OFFSET) / SCALE
        pos = {tuple(np.argwhere(np.isclose(ex[name][0], marker))[0]) for name in ("I0", "I1")}
        pos |= {tuple(np.argwhere(np.isclose(ex["targets"][j, 0], marker))[0]) for j in range(9)}
        assert len(pos) == 1  # the marker landed on the same pixel in all frames
        assert ex["I0"].flags["C_CONTIGUOUS"]


def test_augment_is_a_rotation_or_flip():
    a = {"x": np.arange(16, dtype=float).reshape(1, 4, 4)}
    out = augment_arrays(a, np.random.default_rng(3))["x"]
    assert sorted(out.ravel()) == sorted(a["x"].ravel())


def test_bad_inputs_are_rejected():
    bt, valid, t = _window()
    with pytest.raises(ValueError):
        build_example(bt, valid, t, offset_K=OFFSET, scale_K=SCALE, target="middle")
    with pytest.raises(ValueError):
        build_example(bt, valid[:-1], t, offset_K=OFFSET, scale_K=SCALE)


def test_normalize_frames_is_float32_and_finite():
    x = normalize_frames(np.array([[np.nan, 320.0]]), np.array([[False, True]]), OFFSET, SCALE)
    assert x.dtype == np.float32 and x[0, 0] == 0.0 and x[0, 1] == pytest.approx(1.0)
