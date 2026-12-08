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

## Phase 2: no-training fixes (2026-12-08)

**Changed**
- T1 fusion: zero-shot RIFE inside a soft core mask built from the inputs only (below 220 K, grown 8 px, feathered), ft_l1_ref elsewhere (+27 lines).
- T2 cold-wins blending: RIFE's mask reweighted in log space so the colder warped frame wins; warps and mask captured with a hook and checked against RIFE's own output; one follow-up fix (`5cad04f`, default RIFE folder) (+92).
- T3 diagnostic: coldest-spot error of each warped frame vs the blend (+66).
- T4 `4986a9b` cold IoU metric; every validation method rescored; cold-tail runs reported (+22 code).
- T5 extra frames: refinement can take the frames 10 min before and after; windows without both are skipped. Band 8 deferred (needs a new download for all 11 storms) (+46).
- Also Phase 2 tests (+80) and 8 decision lines. Code added: 253 lines across 5 tasks, all under 150 each.

**Tests:** 56 / 56 passed in 10.3 s (slowest: refinement-learning test, 6.7 s).

**Results** (validation; paired = A minus B on the same windows, 95% block-bootstrap CI)

| Model | Rapid MAE (K) | Coldest-spot error (K) | Cold IoU | Top F1 |
|---|---|---|---|---|
| Zero-shot RIFE | 1.543 | +0.423 | 0.970 | 0.649 |
| Previous best: fine-tuned + refinement (L1) | **1.078** | +1.042 | 0.981 | 0.654 |
| **Fine-tuned + refinement (cold-tail)** | 1.118 | **−0.007** | 0.980 | 0.655 |

- New best vs previous best: core −1.05 K [−1.18, −0.96] for +0.04 K [0.035, 0.042] rapid MAE; cold IoU −0.001 and top F1 0.000 [−0.020, 0.013], so no invented cold.
- New best vs zero-shot RIFE: better on both axes, rapid MAE −0.43 K [−0.43, −0.41] and core −0.43 K [−0.51, −0.39].
- Diagnostic (T3): warped frames are about equally cold for zero-shot and fine-tuned RIFE (+0.31/+0.44 vs +0.36/+0.52 K), but the blend is +0.42 vs +1.01 K. Fine-tuning's warming comes from the blend mask, not the flow. Reconstruction error 0.000 K.
- Cold-wins (T2): no τ met the pre-set rule (≤ 0.05 K rapid-MAE cost); the mildest, τ = 8, cost 0.12 K for a 0.10 K cooler core. Not adopted.
- Fusion (T1): storm scores identical to zero-shot RIFE (the core mask covers the scored storm area), rapid MAE 1.189 K; dominated by the cold-tail model.

**Surprises**
- The cold-tail loss, a training fix, beat both no-training fixes outright.
- Exploratory (outside the pre-set rule): cold-wins on fine-tuned RIFE, τ = 8, cooled the core only 1.01 → 0.81 K and raised rapid MAE 1.14 → 1.36 K, despite the diagnostic pointing at the blend.
- Small τ invents cold: cold area 1.034 at τ = 0.5.
- The best epoch's core error (−0.007 K) is a favourable draw; epochs 12–20 range +0.05 to +0.09 K, so "near zero, about +0.05 K" is the fair summary.

**For the report**
Fine-tuned RIFE's warped frames keep the core about as cold as zero-shot RIFE's; the extra 0.6 K of warming comes from its learned blend, which averages two slightly misaligned cold spots, the double penalty in action. Replacing the pixel loss's view of the core with a position-free cold-tail loss removes it: the refined model's coldest-spot error drops by 1.05 K (95% CI 0.96–1.18) at a 0.04 K cost in rapid-change MAE, with cold-area overlap and overshooting-top agreement unchanged. Post-hoc fixes (cold-wins blending, fusion) cool the core only by giving up pixel accuracy.

**Next**
- Launch the extra-frames run (about 50 min; it starts from the cold-tail model, so it tests H2 against the new best):
  `python -m sms.train --run ft_tail_ref_4f --model refine --base rife --base-ckpt runs/ft_tail/best.pt --loss tail --context --device cuda`
- Check: its first line reports how many training samples have both neighbour frames. If it is far below 1,392, H2 is tested on a smaller set; say so in the report.
- Commit this file, tag `phase-3-start`, then say "Start Phase 3".
