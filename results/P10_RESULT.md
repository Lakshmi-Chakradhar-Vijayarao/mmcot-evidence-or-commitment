# PLAN_v10 result: base and large (`results/p10_results.json`)

- Script `p10_analysis.py`, hash `8574712e03800b67` = frozen.
- Base was analysed first, on 29 Nov, as PLAN_v10 allows. This second run adds large.
- Its base block is identical to the frozen base result (`results/p10_results_base_run1.json`); checked programmatically.
- Runs: rationale-free IAP direct-answer model with MM-CoT's full 20-epoch recipe.

| | Direct answer (ours) | Released pipeline | Δ [skill CI], p | Frozen label | MM-CoT Table 6 "w/o two-stage" |
|---|---|---|---|---|---|
| Base (3 seeds, SD 0.22) | **88.02** | 85.95 | **+2.07** [0.41, 4.03], p = 0.014 | no detectable rationale benefit | 82.62 |
| Large (1 seed) | **90.00** | 90.45 | **−0.45** [−1.56, 0.61], p = 0.46 | no detectable rationale benefit | 84.56 |

**Large run details:**
- 3 Kaggle sessions (T4): paused, paused, done. 2×4 batch with gradient checkpointing; peak 12.3 GiB. Amendment 1 applies.
- Best validation 89.01 at epoch 20. Validation was still rising slightly at the end: 88.89 at epoch 12, 89.01 at epoch 20.

**Reading:**
- Under the paper's own recipe, a model that never generates or reads a rationale matches the two-stage pipeline at large size. At base size it beats it.
- The ablation in Table 6 understates direct answering by 5.4 pt at both sizes.
- **Limits:** one seed at large; ScienceQA only; vision features as released.
