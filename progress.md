# Progress

## Phase 1: setup and training (2026-12-07)

**Changed**
- T1 merge and dead-code deletion: skipped by choice; Phase 1 runs in a separate local copy (dup1, branch w4), nothing pushed.
- T2 `909dbad` test-storm lock: `load_index` raises unless `FINAL_TEST=1`; `allow_test` removed everywhere; pipeline index checks use `read_full_index` (+47 lines).
- T3 `09a1ad0` cold-tail loss: L1 between the sorted coldest 1% of pixels per patch, added to Charbonnier L1 with λ = 1 (+25).
- T4 `bd6927f` Himawari downloader: switched from the fixed Japan area to the Target area (R301–R304, 2.5 min) (+50).
- T5 `2acd036` blend, flow and zero-shot RIFE scored on all 5 train storms (validation already scored): results only.
- T6 `a9625b0` CIs: moving-block bootstrap (1-h blocks, 1,000 resamples, storms weighted equally) and paired differences (+78).
- Also `b207ead` Phase 1 tests (+131), `c6cc254` decisions log (5 lines). Code added: 200 lines across 4 tasks, all under 150 each.

**Tests:** 50 / 50 passed in 10.8 s (slowest: refinement-learning test, 7.0 s).

**Results** (validation, 95% block-bootstrap CIs; paired = A minus B on the same windows)

| Comparison | Rapid MAE (K) | Coldest-spot error (K) |
|---|---|---|
| Zero-shot RIFE vs flow | +0.29 [0.27, 0.30] | **−0.82 [−0.93, −0.74]** |
| Fine-tuned RIFE vs zero-shot | **−0.40 [−0.41, −0.38]** | +0.59 [0.52, 0.67] |
| Cold loss vs plain loss | +0.006 [0.005, 0.007] | +0.012 [0.003, 0.020] |
| Refinement vs fine-tuned | **−0.07 [−0.07, −0.06]** | +0.03 [−0.00, 0.06], no difference |

- Every difference in the trade-off is real at 95%: fine-tuning lowers rapid MAE by 0.40 K and warms the core by 0.59 K.
- Refinement: edges ×1.044 [1.042, 1.046] and top F1 +0.054 [0.040, 0.067], both real; core unchanged.
- Flow vs blend: no difference in core error (−0.003 [−0.10, 0.06]) despite 3.4 K lower rapid MAE.
- Storm by storm (7 train + validation storms, untrained methods): zero-shot RIFE has the smallest coldest-spot error in all 7, and flow the lowest rapid MAE in all 7. Sign test p = 0.016.
- Previous best is unchanged: no new model yet (the cold-tail runs are next).

**Surprises**
- The CIs are narrow because they resample windows within each storm; they do not capture storm-to-storm variation, the larger uncertainty with 2 validation storms. The 7/7 storm count covers that gap.
- The cold loss's +0.012 K core change is "real" but negligible: the cold loss simply does nothing.
- One combined commit (331 lines) broke the 150-line rule; it was split per task before any push.
- Target-area boxes are 500 × 500 pixels at 2 km, the same as GOES mesoscale patches. Lan's coldest tops are warmer (206–215 K) than Mawar (188–191 K) and Shanshan (199–201 K), so it may have few overshooting tops.

**For the report**
Standard interpolation metrics and storm-aware metrics rank methods differently on all 7 development storms: optical flow has the lowest pixel error, while zero-shot RIFE keeps the storm's coldest spot at less than half the warming. Fine-tuning on a pixel loss lowers rapid-change error by 0.40 K but warms the core by 0.59 K (95% CI 0.52–0.67), consistent with the double penalty; weighting cold pixels more does not change this.

**Next**
- Launch the cold-tail runs (about 100 min):
  `python -m sms.train --run ft_tail --model rife --loss tail --device cuda; python -m sms.train --run ft_tail_ref --model refine --base rife --base-ckpt runs/ft_tail/best.pt --loss tail --device cuda`
- Check: the typhoon boxes moved with the storms (Mawar 12.8→13.4°N near Guam, Lan 32.7→33.2°N toward Wakayama, Shanshan 30.6→31.1°N toward Kagoshima), matching their known tracks; nothing to fix.
- Commit this file, tag `phase-2-start`, then say "Start Phase 2".
