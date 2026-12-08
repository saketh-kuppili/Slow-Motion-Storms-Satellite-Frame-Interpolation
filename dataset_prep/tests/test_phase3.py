"""Phase 3: Himawari scoring, the one-time test run and the deliverables (read saved result files only)."""

import csv
import importlib.util
import json
from pathlib import Path

from sms import himawari
from sms.config import load_config, load_splits, reports_dir

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_report", ROOT / "scripts" / "make_report.py")
make_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_report)


def rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_himawari_brightness_temperatures_are_physical():
    ranges = json.loads((reports_dir() / "eval" / "himawari" / "bt_range.json").read_text())
    assert set(ranges) == set(himawari.TYPHOONS)
    for name, (lo, hi) in ranges.items():
        assert 170.0 <= lo < hi <= 330.0, (name, lo, hi)


def test_himawari_and_goes_share_the_normalization():
    norm = load_config()["normalization"]
    assert (himawari.OFFSET_K, himawari.SCALE_K) == (norm["offset_K"], norm["scale_K"])


def test_himawari_scores_exactly_the_three_scan_times():
    files = list((reports_dir() / "eval" / "himawari").glob("*/frames.csv"))
    assert files, "no Himawari results yet"
    for f in files:
        assert {round(float(r["t"]), 6) for r in rows(f)} == set(himawari.HIDDEN_T), f


def test_final_results_cover_every_test_storm_and_method():
    test_storms = set(load_splits()["test"])
    for m in make_report.FINAL_METHODS:
        path = reports_dir() / "eval" / "test" / m / "events.csv"
        assert path.exists(), f"no test results for {m}"
        assert {r["event_id"] for r in rows(path)} == test_storms, m


def test_deliverables_exist():
    final = reports_dir() / "final"
    for f in ("results_table.md", "ci_table.md", "per_event.md", "paired_differences.md", "fig_core_error.png"):
        assert (final / "test" / f).exists(), f
    assert (final / "validation" / "fig_blend_diagnostic.png").exists()
    assert list((final / "himawari").glob("demo_*.gif")), "no Himawari GIF"
