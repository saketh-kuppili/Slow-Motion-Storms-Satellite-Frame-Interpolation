"""Tests for sms.models and sms.train's loss (need torch; skipped where it is not installed).

RIFE itself is not loaded here: the --dry-run of sms.train checks it against the real weights.
"""

import pytest

torch = pytest.importorskip("torch")

from sms.models import Interpolator, UNet  # noqa: E402
from sms.train import COLD_ALPHA, interp_loss  # noqa: E402


def test_unet_starts_at_zero_and_keeps_odd_sizes():
    net = UNet(in_ch=4)
    x = torch.randn(2, 4, 250, 250)  # not a multiple of 8, like a full 500 px frame halved
    y = net(x)
    assert y.shape == (2, 1, 250, 250)
    assert torch.count_nonzero(y) == 0


def test_refinement_on_blend_starts_exactly_at_the_blend():
    net = Interpolator("refine", rife_model=None, base="blend")
    I0, I1 = torch.rand(3, 1, 64, 64), torch.rand(3, 1, 64, 64)
    t = torch.tensor([0.1, 0.5, 0.9])
    out = net(I0, I1, t)
    blend = (1 - t.view(-1, 1, 1, 1)) * I0 + t.view(-1, 1, 1, 1) * I1
    assert torch.allclose(out, blend)
    assert all(p.requires_grad for p in net.trainable_parameters()) and net.trainable_parameters()


def test_refinement_learns_a_simple_correction():
    torch.manual_seed(0)
    net = Interpolator("refine", rife_model=None, base="blend")
    opt = torch.optim.Adam(net.trainable_parameters(), lr=1e-3)
    I0, I1, t = torch.full((4, 1, 32, 32), 0.5), torch.full((4, 1, 32, 32), 0.5), torch.full((4,), 0.5)
    target = torch.full((4, 1, 32, 32), 0.45)  # the truth is 7 K colder than the blend
    valid = torch.ones_like(target, dtype=torch.bool)
    first = interp_loss(net(I0, I1, t), target, valid, "l1").item()
    for _ in range(200):
        opt.zero_grad()
        interp_loss(net(I0, I1, t), target, valid, "l1").backward()
        opt.step()
    assert interp_loss(net(I0, I1, t), target, valid, "l1").item() < 0.2 * first


def test_cold_loss_weights_only_truly_cold_pixels():
    target = torch.zeros(1, 1, 2, 2)
    target[0, 0, 0, 0] = (210.0 - 180.0) / 140.0   # cold pixel (210 K)
    target[0, 0, 1, 1] = (280.0 - 180.0) / 140.0   # warm pixel
    target[0, 0, 0, 1] = target[0, 0, 1, 0] = target[0, 0, 1, 1]
    valid = torch.ones_like(target, dtype=torch.bool)
    err_cold, err_warm = target.clone(), target.clone()
    err_cold[0, 0, 0, 0] += 0.1   # the same error, once on the cold pixel ...
    err_warm[0, 0, 1, 1] += 0.1   # ... once on a warm pixel
    assert interp_loss(err_cold, target, valid, "l1").item() == pytest.approx(interp_loss(err_warm, target, valid, "l1").item())
    assert interp_loss(err_cold, target, valid, "cold") > interp_loss(err_warm, target, valid, "cold")
    w_total = 3 + (1 + COLD_ALPHA)
    assert interp_loss(err_cold, target, valid, "cold").item() == pytest.approx(
        ((1 + COLD_ALPHA) * (0.1 ** 2 + 1e-6) ** 0.5 + 3 * 1e-3) / w_total, rel=1e-4)


def test_invalid_pixels_do_not_count():
    target = torch.zeros(1, 1, 4, 4)
    pred = target.clone()
    pred[0, 0, 0, 0] = 5.0
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[0, 0, 0, 0] = False
    assert interp_loss(pred, target, valid, "l1").item() == pytest.approx(1e-3, rel=1e-4)


def test_bad_settings_are_rejected():
    with pytest.raises(ValueError):
        interp_loss(torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2), torch.ones(1, 1, 2, 2, dtype=torch.bool), "mse")
    with pytest.raises(ValueError):
        Interpolator("rife", rife_model=None)
    with pytest.raises(ValueError):
        Interpolator("refine", rife_model=None, base="flow")
