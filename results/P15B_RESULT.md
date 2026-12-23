# PLAN_v15 Part B result: rationale reliability vs format (run once, 2026-12-08; `results/p15b_results.json`)

- Script `p15b_analysis.py`, hash `8c6082fcba966c72` = frozen; run once after all 6 runs existed. Stdout: `results/p15b_run_stdout.txt`.
- Runs: R0 / Rhalf / Rnat × seeds 0, 1 (Kaggle, 8 Dec). For every run, the code cells Kaggle executed are identical to the frozen notebook (hashes in PLAN_v15). `phase15.py` and `build_phase15.py` hashes match too. Logs end normally; the only "ERROR" lines are pip dependency-resolver warnings at setup.
- Arms share the frozen stage-2 recipe and the same training size (N = 11,636). They differ only in the share of wrong rationales among those that state an option: R0 0%, Rhalf 11.1%, Rnat 18.9% (natural rate).
- Comparator: PLAN_v12 keep (gold rationales). NAT: n = 273 natural errors. CIs: skill-clustered 95%.

## Accuracy (%)

| Arm | Wrong share in training | NAT | NAT_IMG | FC | ALL | Follow rate on NAT | NAT, blank image |
|---|---|---|---|---|---|---|---|
| keep (gold) | — | 1.1 | 0.0 | 99.8 | 85.9 | 98.0 | — |
| R0 | 0% | 2.4 | 1.8 | 99.9 | 86.7 | 97.3 | 2.0 |
| Rhalf | 11.1% | 15.4 | 18.0 | 98.0 | 86.7 | 81.0 | 11.5 |
| Rnat | 18.9% | 29.9 | 32.5 | 95.1 | 86.1 | 62.6 | 27.8 |
| *crossfit (PLAN_v13, for reference)* | *19.2%* | *31.1* | *35.3* | *95.6* | *86.3* | *61.7* | — |

## Contrasts (Δ pt [95% CI], cluster-permutation p)

| Contrast | NAT | FC | ALL |
|---|---|---|---|
| **A, format = R0 − keep** | **+1.3 [0.0, 3.6]**, p = 0.25 | +0.1 [0.0, 0.3] | +0.8 [0.2, 1.5] |
| **B, reliability = Rnat − R0** | **+27.5 [16.2, 38.0]**, p < 0.001 | −4.8 [−7.9, −2.4] | −0.5 [−1.4, 0.4] |
| Rhalf − R0 | +13.0 [3.5, 24.1], p = 0.001 | −2.0 [−3.4, −0.8] | +0.0 [−0.7, 0.9] |
| Rnat − Rhalf | +14.5 [10.3, 18.1], p < 0.001 | −2.8 [−5.0, −1.2] | −0.6 [−1.2, −0.0] |

## Against the committed predictions

- **H15b label: "reliability drives recovery". This was the prediction, so it held.** B's lower bound is 16.2 > 0 and B ≥ 10. A's lower bound is 0.0, so not > 0.
- **Kill ("format drives recovery") not met.** R0 is matched to crossfit in format but never sees a wrong rationale, and it recovers 2.4%, close to keep's 1.1%.
- NAT accuracy bands: R0 2.4 (≤ 10 ✓); Rhalf 15.4 (10–25 ✓); Rnat 29.9 (25–35 ✓).
- A = 1.3 (< 8 ✓). B = 27.5 (≥ 15 ✓).
- Monotone R0 ≤ Rhalf ≤ Rnat ✓, roughly linear in the wrong share (+13.0, then +14.5).
- FC cost grows with the wrong share: 99.9 → 98.0 → 95.1 ✓.
- **"Part C carries over": partly failed** (secondary: `p15b_partc_secondary.py` → `results/p15b_partc_secondary.json`). The script reuses `p15c_analysis.py` unchanged; `p15c_results.json` is untouched.

  | Arm | Departs (%) | Observed | Predicted by fallback | Residual [CI] | Part C label |
  |---|---|---|---|---|---|
  | R0 | 2.7 | 2.4 | 2.4 | 0.0 | too few departures |
  | Rhalf | 19.0 | 15.4 | 14.7 | +0.7 [−0.2, 1.6] | fallback explains |
  | Rnat | 37.4 | 29.9 | 25.0 | **+4.9 [1.4, 8.1]** | **exceeds fallback** |
  | crossfit (Part C) | 38.3 | 31.1 | 27.1 | +4.0 [−0.4, 7.9] | fallback explains |

  The fallback predicts 84% of Rnat's NAT accuracy and 95% of Rhalf's, but Rnat's residual excludes 0. Rnat and crossfit have nearly the same training data and give nearly the same numbers. The label difference is therefore one CI crossing 0, not a different mechanism. Even so, by the Part C rule the prediction fails for Rnat, as it did for C2 and corrupt.
- Secondary: no accuracy cost for Rnat vs keep on ALL (+0.3) ✓.

## Reading

1. **What lets the answer stage recover natural errors is how reliable its training rationales are, not how they look.** Matching the format of generated rationales without any wrong ones (R0) recovers nothing. Recovery rises step by step with the share of wrong rationales seen in training. This removes the format confound flagged on F-35 (8 Dec correction).
2. **Recovery trades against trust when the rationale is right.** *(Corrected 9 Dec, see `results/EXPLORATORY_item_selectivity_9Dec.md`: the reader does not learn a single trust level. Departures are item-specific (7.7× more often on wrong rationales) and concentrate where its question-only answer conflicts with the stated one. The sentences below are superseded on that point.)* Every point of NAT recovery comes with lost FC accuracy (FC −4.8 for Rnat). On ALL, the two cancel. The reader appears to learn a single trust level for stated answers, set by how often they were right in training. It does not appear to learn *which* rationales to distrust.
3. **When it departs, it mostly falls back on question-only knowledge** (84–95% of accuracy predicted by the IAP20 fallback). Recovery is mostly not image use: blanking the image costs 2.0 pt for Rnat and 3.8 pt for Rhalf.
4. Together with Part C, this supports the working account: the rationale helps only through the answer it encodes; trust in that answer is set by training-time reliability; and when the reader does not follow, it uses what the question alone supports.

## Limits (stated in advance, still apply)

- **B mixes "saw wrong rationales" with "trained on the W questions".** R0 excludes the 1,090 W questions, which are harder than average; Rnat includes most of them. Rhalf moves both halfway, so the dose-response cannot separate them. Separating them needs an arm that includes the W questions with their stated answer corrected or removed.
- A compares gold with generated rationales, so it is the joint format-and-content effect.
- One stage-1 model; 2 seeds per arm.
