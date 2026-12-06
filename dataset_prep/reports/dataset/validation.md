# Dataset validation

Overall: **PASS**

| Check | Result | Items checked | Failures |
|---|---|---|---|
| segment_projection_and_grid | pass | 13 | 0 |
| raw_file_grid_reconfirmed | pass | 39 | 0 |
| core_timing | pass | 763 | 0 |
| t_fractions_recomputed | pass | 763 | 0 |
| context_frames | pass | 1473 | 0 |
| context_absence_genuine | pass | 53 | 0 |
| patch_bounds_and_validity | pass | 3052 | 0 |
| bt_physical_range | pass | 3052 | 0 |
| split_consistency | pass | 763 | 0 |
| leakage | pass | 763 | 0 |
| source_content_disjoint | pass | 3900 | 0 |
| train_only_statistics | pass | 443998649 | 0 |
| normalization_round_trip | pass | 100001 | 0 |
| calibration_reports | pass | 288 | 0 |

## Summary

```json
{
  "n_windows": 763,
  "n_patches": 3052,
  "context_before_available_fraction": 0.9659239842726082,
  "context_after_available_fraction": 0.9646133682830931,
  "ctx_before_offset_s": {
    "n": 737,
    "min": -600.234,
    "mean": -600.0001750339212,
    "max": -599.801,
    "std": 0.034112838947189444
  },
  "ctx_after_offset_s": {
    "n": 736,
    "min": 1199.747,
    "mean": 1200.00090625,
    "max": 1200.277,
    "std": 0.034891145383249875
  },
  "ctx_before_offset_gap_units": {
    "n": 737,
    "min": -1.000708,
    "mean": -0.9999990203527815,
    "max": -0.999518,
    "std": 9.719007866226432e-05
  },
  "ctx_after_offset_gap_units": {
    "n": 736,
    "min": 1.999293,
    "mean": 2.0000009782608696,
    "max": 2.000483,
    "std": 9.725607483662436e-05
  },
  "endpoint_span_s": {
    "n": 763,
    "min": 599.801,
    "mean": 600.0002437745741,
    "max": 600.234,
    "std": 0.03379683843561107
  },
  "max_t_deviation": {
    "n": 763,
    "min": 2.7e-05,
    "mean": 0.003125505897771953,
    "max": 0.005163,
    "std": 0.0022779267144230923
  },
  "normalization_round_trip_max_error_K": 3.0517578125e-05,
  "calibration_max_abs_diff_K": 0.03074226015144177,
  "calibration_n_scans_compared": 288
}
```
