| Comparison (A vs B) | Metric | A vs B as | Estimate | 95% CI | Real difference? |
|---|---|---|---|---|---|
| Optical flow vs Linear blend | rapid_mae | difference | -3.356 | [-3.552, -3.086] | yes |
| Optical flow vs Linear blend | min_err | difference | -0.003 | [-0.096, 0.058] | no |
| Optical flow vs Linear blend | edge_ratio | ratio | 1.052 | [1.039, 1.065] | yes |
| Optical flow vs Linear blend | f1 | difference | +0.161 | [0.117, 0.190] | yes |
| RIFE zero-shot vs Optical flow | rapid_mae | difference | +0.285 | [0.266, 0.301] | yes |
| RIFE zero-shot vs Optical flow | min_err | difference | -0.822 | [-0.932, -0.736] | yes |
| RIFE zero-shot vs Optical flow | edge_ratio | ratio | 1.120 | [1.110, 1.135] | yes |
| RIFE zero-shot vs Optical flow | f1 | difference | +0.060 | [0.042, 0.081] | yes |
| RIFE fine-tuned (L1) vs RIFE zero-shot | rapid_mae | difference | -0.398 | [-0.407, -0.384] | yes |
| RIFE fine-tuned (L1) vs RIFE zero-shot | min_err | difference | +0.590 | [0.517, 0.671] | yes |
| RIFE fine-tuned (L1) vs RIFE zero-shot | edge_ratio | ratio | 0.977 | [0.975, 0.979] | yes |
| RIFE fine-tuned (L1) vs RIFE zero-shot | f1 | difference | -0.049 | [-0.059, -0.033] | yes |
| RIFE fine-tuned (cold) vs RIFE fine-tuned (L1) | rapid_mae | difference | +0.006 | [0.005, 0.007] | yes |
| RIFE fine-tuned (cold) vs RIFE fine-tuned (L1) | min_err | difference | +0.012 | [0.003, 0.020] | yes |
| RIFE fine-tuned (cold) vs RIFE fine-tuned (L1) | edge_ratio | ratio | 0.999 | [0.999, 1.000] | yes |
| RIFE fine-tuned (cold) vs RIFE fine-tuned (L1) | f1 | difference | +0.005 | [-0.003, 0.014] | no |
| Fine-tuned + refinement (L1) vs RIFE fine-tuned (L1) | rapid_mae | difference | -0.066 | [-0.069, -0.059] | yes |
| Fine-tuned + refinement (L1) vs RIFE fine-tuned (L1) | min_err | difference | +0.030 | [-0.002, 0.058] | no |
| Fine-tuned + refinement (L1) vs RIFE fine-tuned (L1) | edge_ratio | ratio | 1.044 | [1.042, 1.046] | yes |
| Fine-tuned + refinement (L1) vs RIFE fine-tuned (L1) | f1 | difference | +0.054 | [0.040, 0.067] | yes |
