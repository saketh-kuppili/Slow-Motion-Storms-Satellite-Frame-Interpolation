"""Phase 2: fusion mask, cold-wins blending, the neighbour-frame dataset and cold IoU (synthetic data only)."""

import inspect

import numpy as np
import pytest

from sms import metrics as M
from sms.baselines import core_mask

CFG = {"normalization": {"offset_K": 180.0, "scale_K": 140.0}, "quality": {"usable_dqf": [0]}}


def two_inputs():
    I0, I1 = np.full((64, 64), 280.0), np.full((64, 64), 280.0)
    I0[20:30, 20:30], I1[24:34, 26:36] = 205.0, 205.0  # a cold core that moved between the inputs
    return I0, I1


# ---------------------------------------------------------------- fusion mask
def test_core_mask_takes_only_the_two_input_frames():
    assert list(inspect.signature(core_mask).parameters) == ["I0_K", "I1_K"]


def test_core_mask_is_soft_and_bounded():
    m = core_mask(*two_inputs())
    assert m.min() >= 0.0 and m.max() <= 1.0
    assert np.any((m > 0.01) & (m < 0.99))  # feathered edges
    assert m[25, 25] == pytest.approx(1.0, abs=1e-6) and m[0, 0] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------- cold-wins blending
@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def test_cold_wins_mask_equals_rife_mask_for_large_tau(torch):
    from sms.rife import cold_wins_mask

    torch.manual_seed(0)
    Mk = torch.rand(1, 1, 16, 16) * 0.98 + 0.01
    K0, K1 = 200 + 80 * torch.rand(1, 1, 16, 16), 200 + 80 * torch.rand(1, 1, 16, 16)
    assert torch.allclose(cold_wins_mask(Mk, K0, K1, tau=1e9), Mk, atol=1e-4)


def test_cold_wins_mask_picks_the_colder_frame_for_small_tau(torch):
    from sms.rife import cold_wins_mask

    Mk = torch.full((1, 1, 4, 4), 0.5)
    K0 = torch.tensor([[200.0, 280.0, 210.0, 260.0]]).repeat(4, 1)[None, None]
    K1 = torch.tensor([[280.0, 200.0, 260.0, 210.0]]).repeat(4, 1)[None, None]
    Mp = cold_wins_mask(Mk, K0, K1, tau=0.01)
    blended = Mp * K0 + (1 - Mp) * K1
    assert torch.allclose(blended, torch.minimum(K0, K1), atol=1e-3)


# ---------------------------------------------------------------- neighbour-frame dataset
def test_neighbour_frame_dataset_has_no_window_without_both_neighbours(monkeypatch):
    import sms.torch_data as td

    windows = [{"window_id": f"w{i}", "ctx_before_available": b, "ctx_after_available": a}
               for i, (b, a) in enumerate([("1", "1"), ("0", "1"), ("1", "0"), ("0", "0"), ("1", "1")])]
    patches = [{"window_id": w["window_id"], "event_id": "E1", "kind": "random", "patch_id": w["window_id"] + "_p"}
               for w in windows]
    monkeypatch.setattr(td, "load_index", lambda split: (windows, patches))
    ds = td.StormWindows("train", require_context=True, cfg=CFG)
    assert [w["window_id"] for w, _ in ds.items] == ["w0", "w4"]
    assert all(td.has_context(w) for w, _ in ds.items)
    assert len(td.StormWindows("train", cfg=CFG)) == 5  # without the flag nothing is dropped


# ---------------------------------------------------------------- cold IoU
def test_cold_iou_is_one_for_a_perfect_core_and_lower_when_it_moves():
    true = np.full((64, 64), 280.0)
    true[20:30, 20:30] = 205.0
    shifted = np.roll(true, 5, axis=1)
    ok = np.ones_like(true, bool)
    assert M.cold_core_metrics(true, true, ok)["cold_iou"] == 1.0
    assert M.cold_core_metrics(shifted, true, ok)["cold_iou"] == pytest.approx(50 / 150)
