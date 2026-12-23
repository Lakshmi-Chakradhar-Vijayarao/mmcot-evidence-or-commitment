# PLAN_v10 result, base (run 2026-11-29; `results/p10_results_base_run1.json`)

- Script `p10_analysis.py`, hash `8574712e03800b67` = frozen.
- PLAN_v10 allows base to be analysed first while large is still running. This base result is now frozen.
- Runs: rationale-free IAP direct-answer model, MM-CoT's full 20-epoch recipe, 3 seeds. Each run took one Kaggle session (T4, batch 8).

## H10, base: direct answer − released pipeline (85.95%)
- Direct answer **88.02%** (seeds 88.26 / 87.83 / 87.97; SD 0.22).
- Δ **+2.07 pt [0.41, 4.03]** (skill-clustered), cluster permutation p = 0.014.
- **Frozen label: "no detectable rationale benefit"** (direct answer within 1 pp of, or above, the pipeline). The direct-answer model is above the pipeline, and the CI excludes 0.
- MM-CoT Table 6 reports 82.62% for "w/o two-stage framework". Under the paper's own recipe we get 88.02%, which is 5.4 pt higher.
- Secondary, 20 vs 10 epochs: +1.27 / +1.04 / +1.46 pt by seed; all CIs above 0.

**Large:** session 3 of at most 5 is running. It is analysed when complete, against 90.45% (pipeline) and 84.56% (Table 6).
