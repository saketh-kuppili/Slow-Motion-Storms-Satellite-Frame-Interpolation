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

## Phase 3: generalization and final results (2026-12-08)

**Changed**
- T1 Himawari-9: band 13 via satpy, Target scans R301→R301 of the next timeline with R302–R304 hidden (t = 0.25, 0.5, 0.75); windows off one grid skipped (none were); the GOES cold-centred patch rule; 43 of 43 windows scored on 3 typhoons (+125 lines).
- T2 extra-frames run scored against its 2-frame baseline on the same windows (+9).
- T3 frozen (`frozen` tag, checkpoint SHA-256 hashes), then every final method scored once on the 4 test storms with `FINAL_TEST=1`.
- T4 core-error and diagnostic figures, Himawari GIF, 1-hour bootstrap blocks on Himawari (6 windows) (+61, +56, +12).

**Tests:** 60 / 61 passed in 11.1 s. Failing: the line-budget rule. Commit "P3.T1" added 181 lines because the hand-off file already held task 4's GIF function (56 lines). Each task was under 150 on its own (125 and 56). Left failing and reported: splitting it would rewrite history after the frozen test run.

**Results**

Test storms (4, including the GOES-19 storm; never seen during development; paired = A minus B, 95% CI):

| Model | Rapid MAE (K) | Coldest-spot error (K) | Top F1 |
|---|---|---|---|
| Optical flow | 1.706 | +1.338 | 0.491 |
| Zero-shot RIFE | 2.051 | +0.581 | 0.579 |
| Fine-tuned (L1) | 1.605 | +1.312 | 0.497 |
| Fine-tuned + refinement (L1), previous best | **1.534** | +1.273 | 0.539 |
| **Fine-tuned + refinement (cold-tail)** | 1.577 | **+0.211** | **0.589** |

- Cold-tail vs previous best: core −1.06 K [−1.20, −0.96] for +0.04 K [0.036, 0.049] rapid MAE, the same as validation (−1.05 K, +0.04 K); top F1 +0.049 [0.038, 0.063].
- Cold-tail vs zero-shot RIFE: better on both, rapid MAE −0.48 K [−0.50, −0.45] and core −0.37 K [−0.42, −0.33].
- Storm by storm: cold-tail + refinement has the smallest core error of all methods and lower rapid MAE than zero-shot RIFE in 4 of 4 test storms (6 of 6 held-out storms); Milton (E09) reaches −0.000 K.
- Every earlier pattern repeats on test: flow wins pixels while RIFE keeps the core; fine-tuning warms the core (+0.73 K [0.64, 0.85]); the cold-weighted loss does nothing (+0.007 K [−0.005, 0.011]); fusion's core equals zero-shot RIFE's.

Himawari-9 (3 typhoons, 43 windows, 95% CIs): cold-tail + refinement vs zero-shot RIFE: core −0.25 K [−0.34, −0.16], rapid MAE −0.35 K [−0.36, −0.34]; vs previous best: core −0.52 K [−0.54, −0.32] for +0.02 K [0.018, 0.028].

H2 (extra frames), same windows: core +0.195 K [0.160, 0.249] worse on validation and +0.171 K [0.155, 0.191] on test. Not supported.

**Surprises**
- Validation was optimistic about the best model's core: −0.007 K there, +0.21 K on test. Expected: its epoch was chosen on validation and was a favourable draw (epochs 12–20 ranged +0.05 to +0.09 K).
- Cold-tail + refinement finds more tops but also some extra ones: test recall 0.435 → 0.548, precision 0.744 → 0.637 vs the previous best (net top F1 +0.049). Cold IoU is nearly unchanged (−0.002), so the cold area is right.
- Refinement helps the core on Himawari (+0.70 → +0.55 K) and a little on test (−0.04 K), but not on validation.
- Some Himawari intervals sit off-centre (e.g. −0.454 [−0.468, −0.232]): with ~14 windows per typhoon, those CIs are rough.

**For the report**
On four held-out GOES storms and three Himawari-9 typhoons the models never saw, standard metrics and storm metrics keep ranking methods differently, and fine-tuning on a pixel loss keeps warming the storm core. A position-free cold-tail loss repeats its validation gain almost exactly on test (core −1.06 K at +0.04 K rapid MAE) and carries over to a new satellite; it trades some overshooting-top precision for recall.

**Next**
- Done. GOES-19 storm G01 (models trained on GOES-16 only): cold-tail + refinement core +0.25 K vs +1.68 K for the previous best and +0.72 K for zero-shot RIFE, at 1.56 vs 1.51 K rapid MAE. The pattern holds on the new satellite.

---

## Summary of all three phases (for the final report)

**Question.** Can frame interpolation recover the nine 1-minute GOES infrared frames between two images 10 minutes apart, without losing the storm features forecasters use? We scored every method twice: with standard image metrics, and with storm metrics (coldest-spot error, cold-area overlap, edge sharpness, overshooting-top agreement, cooling rate) fixed in a written spec before any results.

**Finding 1: standard metrics and storm metrics disagree.** On all 7 development storms, optical flow had the lowest pixel error while zero-shot RIFE kept the coldest spot at less than half the warming (7 of 7 storms). Adding the 4 test storms it holds in 11 of 11 (sign test p ≈ 0.001), including a GOES-19 storm the models were never trained on, and on Himawari-9 typhoons.

**Finding 2: fine-tuning on a pixel loss warms the storm core.** It lowers rapid-change error by 0.40 K but warms the core by 0.59 K (95% CI 0.52–0.67) on validation, and by 0.73 K (CI 0.64–0.85) on held-out test storms. A diagnostic locates the cause: fine-tuned RIFE warps the cold spot as well as zero-shot RIFE does, but its learned blend averages two slightly misaligned cold spots. This is the double penalty: a pixel loss punishes a misplaced cold spot twice, so smearing is the safe answer. Weighting cold pixels more does not help, since it scales both penalties.

**Finding 3: a position-free loss removes the trade-off.** Comparing the sorted coldest 1% of pixels, wherever they are, cuts core warming by 1.05 K (CI 0.96–1.18) at a 0.04 K cost on validation, and by 1.06 K (CI 0.96–1.20) at the same cost on held-out storms. The model beats zero-shot RIFE on both pixel and core accuracy, keeps the cold area right (cold IoU unchanged), and carries over to Himawari-9 (core −0.52 K vs the previous best). Its cost: some extra top-like spots (top precision 0.74 → 0.64 on test), outweighed by higher recall (top F1 +0.05).

**What did not work.** Post-hoc fixes cool the core only by giving up pixel accuracy: cold-wins blending failed the pre-set rule, and fusion is dominated by the cold-tail model. Two extra neighbour frames (H2) made the core slightly worse (+0.20 K on validation, +0.17 K on test). Over 10 minutes these storms barely change their cooling rate, so there may be little for extra frames to add.

**Limits.** 2 validation and 4 test storms; intervals resample windows within storms and do not capture storm-to-storm variation; one training run per setting; the top detector is a simplified Bedka et al. (2010) rule, reported as agreement with that detector, not ground truth; band 8 was not added.

**Future work.** Losses that tolerate small position errors more generally (for example, optimal-transport or neighbourhood losses from forecast verification); extra frames fed to the flow network rather than only the refinement; more storms and seeds for storm-level intervals.
