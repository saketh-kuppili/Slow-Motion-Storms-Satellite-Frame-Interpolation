"""Phase 1: cold-tail loss, untrained methods scored on every train + validation storm, block bootstrap."""

import csv

import numpy as np
import pytest

from sms.config import load_splits, reports_dir
from sms.evaluate import BLOCK_WINDOWS, block_resample, bootstrap_ci

UNTRAINED = ["blend", "flow", "rife"]


# ---------------------------------------------------------------- cold-tail loss
@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def test_tail_loss_is_zero_when_prediction_equals_truth(torch):
    from sms.train import tail_loss

    x = torch.rand(2, 1, 32, 32)
    assert tail_loss(x, x.clone(), torch.ones_like(x, dtype=torch.bool)).item() == 0.0


def test_tail_loss_ignores_where_the_cold_pixels_are(torch):
    from sms.train import tail_loss

    torch.manual_seed(0)
    pred, target = torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32)
    valid = torch.ones_like(pred, dtype=torch.bool)
    shuffled = pred.reshape(2, -1)[:, torch.randperm(32 * 32)].reshape(pred.shape)
    assert tail_loss(shuffled, target, valid).item() == pytest.approx(tail_loss(pred, target, valid).item(), abs=1e-7)


def test_tail_term_adds_to_l1_when_cold_tails_differ(torch):
    from sms.train import interp_loss

    target = torch.full((1, 1, 32, 32), 0.6)
    target[0, 0, :4, :4] = 0.1                 # a small cold core
    pred = target.clone()
    pred[0, 0, :4, :4] = 0.2                   # the core predicted too warm
    valid = torch.ones_like(target, dtype=torch.bool)
    assert interp_loss(pred, target, valid, "tail") > interp_loss(pred, target, valid, "l1")


# ---------------------------------------------------------------- results coverage
def storms_with_results(split: str, method: str) -> set[str]:
    path = reports_dir() / "eval" / split / method / "events.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["event_id"] for r in csv.DictReader(fh)}


def test_untrained_methods_scored_on_every_train_and_validation_storm():
    splits = load_splits()
    for split in ("train", "validation"):
        for method in UNTRAINED:
            assert storms_with_results(split, method) == set(splits[split]), (split, method)


def test_no_results_for_test_storms():
    test_storms = set(load_splits()["test"])
    for path in (reports_dir() / "eval").glob("*/*/events.csv"):
        if path.parts[-3] == "test":
            continue  # written only by the final FINAL_TEST=1 run (Phase 3)
        with open(path, newline="", encoding="utf-8") as fh:
            assert not test_storms & {r["event_id"] for r in csv.DictReader(fh)}, path


# ---------------------------------------------------------------- block bootstrap
def test_block_resample_draws_contiguous_blocks():
    idx = block_resample(50, np.random.default_rng(1))
    assert len(idx) == 50
    for start in range(0, 50 - BLOCK_WINDOWS + 1, BLOCK_WINDOWS):
        block = idx[start:start + BLOCK_WINDOWS]
        assert np.all(np.diff(block) == 1)  # each block is a run of consecutive windows


def test_bootstrap_interval_contains_the_point_estimate():
    rng = np.random.default_rng(0)
    per_event = {e: rng.normal(1.0 + i, 0.5, (80, 1)).cumsum(axis=0) / np.arange(1, 81)[:, None]
                 for i, e in enumerate(["E1", "E2", "E3"])}  # correlated, like neighbouring windows
    point, lo, hi = bootstrap_ci(per_event, lambda x: float(x[:, 0].mean()), n_boot=300)
    assert lo < point < hi and hi - lo > 0
    assert point == pytest.approx(np.mean([v.mean() for v in per_event.values()]))
