# Final dataset summary: sms-goes-abi-c13

Built 2026-12-06T04:02:50+00:00 by `sms summarize`; full details in `final_summary.json`.

Totals: 11 events, 4313 scans, 763 windows, 3052 patches.

| Event | Split | Satellite | Window (UTC) | Scans | Missing | Segments | Windows | Patches | I₋₁ / I₂ / both |
|---|---|---|---|---|---|---|---|---|---|
| B05 | test | goes16 M1 | 2025-03-15T00:00 – 06:00 | 360 | 0 | 2 | 68 | 272 | 64 / 64 / 60 |
| E01 | train | goes16 M1 | 2020-08-10T18:00 – 00:00 | 360 | 0 | 1 | 70 | 280 | 68 / 68 / 66 |
| E02 | train | goes16 M1 | 2021-08-29T06:00 – 12:00 | 359 | 1 | 1 | 68 | 272 | 66 / 65 / 63 |
| E03 | train | goes16 M1 | 2021-12-11T01:00 – 07:00 | 360 | 0 | 1 | 70 | 280 | 68 / 68 / 66 |
| E04 | test | goes16 M2 | 2022-05-12T20:00 – 02:00 | 360 | 0 | 1 | 70 | 280 | 68 / 68 / 66 |
| E05 | train | goes16 M1 | 2022-09-28T06:00 – 12:00 | 720 | 0 | 1 | 70 | 280 | 68 / 68 / 66 |
| E06 | validation | goes16 M1 | 2023-03-25T01:00 – 07:00 | 360 | 0 | 1 | 70 | 280 | 68 / 68 / 66 |
| E07 | train | goes16 M1 | 2024-04-26T19:00 – 01:00 | 360 | 0 | 1 | 70 | 280 | 68 / 68 / 66 |
| E08 | validation | goes16 M1 | 2024-09-26T18:00 – 00:00 | 360 | 0 | 1 | 70 | 280 | 68 / 68 / 66 |
| E09 | test | goes16 M2 | 2024-10-07T14:00 – 20:00 | 354 | 6 | 2 | 67 | 268 | 63 / 63 / 59 |
| G01 | test | goes19 M2 | 2026-04-17T20:00 – 02:00 | 360 | 0 | 1 | 70 | 280 | 68 / 68 / 66 |

| Split | Events | Windows | Patches | Mean BT (K) | SD (K) | p01–p99 (K) | <220 K |
|---|---|---|---|---|---|---|---|
| train | E01, E02, E03, E05, E07 | 348 | 1392 | 260.93 | 29.99 | 199.8–298.4 | 13.50% |
| validation | E06, E08 | 140 | 560 | 262.81 | 30.72 | 198.8–298.0 | 12.91% |
| test | B05, E04, E09, G01 | 275 | 1100 | 260.07 | 29.79 | 200.9–302.6 | 15.12% |

Window start scans: accepted 4163, segment_end 140, missing_minute_scan 10, interval_out_of_tolerance 0, endpoint_gap 0, hidden_time_deviation 0.

Storage: segments 2.52 GB (0.58 MB per frame), index 0.82 MB; materialised patches would need 8.80 GB.

Normalisation: x = (T − 180.0 K) / 140.0 K; training-only z-score reference 260.9307 K ± 29.9883 K.

Validation: **PASS**, 14/14 checks passed.
