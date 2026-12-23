# PLAN_v24 (Paper 0): confirmatory test of the independent-answer-path blend on M3CoT

**Status: FROZEN 18 Dec 2026, approved by the author, before any blend quantity was computed on M3CoT test.** (Drafted 17 Dec as PLAN_v24_DRAFT.md. PLAN_v23 is reserved for counterfactual-pair training; see PLAN_v22.)

## 1. Gate
- **Hypothesis (H24):** a validation-tuned log-linear blend of the rationale-reading answer stage (`keep`) with the rationale-free answer model (IAP17) is more accurate on M3CoT test than `keep` alone. This is Paper 0's solution (ScienceQA H7.3: +2.15 pp [1.56, 2.74], Holm p = 2×10⁻¹², `PLAN_v4.md`), tested on a second dataset.
- **Why existing data cannot answer it:** the blend has only been computed on ScienceQA. Every ScienceQA study after PLAN_v4 was designed after seeing earlier ScienceQA test results (PAPER.md §7, "Test-set reuse"). On M3CoT the two component models exist (PLAN_v17), but no blend was ever computed (`results/P17_RESULT.md`, `p17_analysis.py`: no mixing step).
- **Make / kill:** §5.
- **Next action:**
  - If make: the blend is Paper 0's solution, confirmed on two datasets.
  - If kill: Paper 0 states the solution holds on ScienceQA only.
  - If mixed: report as mixed, with the reason (see §5, the w = 1 case).

## 2. Data status (disclosure)
- **Inputs, already on disk.** All are per-question option probabilities from PLAN_v17:
  - `results_p17_keep_s{0,1}/p17_keep_s{0,1}_{val,test}.json`;
  - `results_p17_iap_s{0,1}/p17iap_s{0,1}_{val,test}.json`.
- **Counts:** val 1,108, test 2,318.
- **What has already been seen on test.** The PLAN_v17 analysis opened the test predictions of both components:
  - keep ALL 45.8, IAP17 ALL 46.7 (`results/P17_RESULT.md`);
  - IAP17 seed 0 test accuracy 45.9 was also seen at download (PLAN_v17 execution note, 9 Dec).
- **What has not been seen:** any blend quantity on test.
- **What this test is, and is not.** It is a pre-registered new analysis of previously opened component outputs, not a fresh test set. M3CoT has no further held-out split. This goes in the paper as a limit.
- **No GPU and no retraining.** Stage-2 weights were never saved (`phase17.py` saves weights only for stage 1), but they are not needed.

## 3. Design (the ScienceQA procedure, unchanged; `iap_analysis.py` H7.3)
- **Mix:** p ∝ exp((1 − w)·log p_keep + w·log p_IAP17) per question; `iap_analysis.mix`, ε = 1e-12.
- **Weight grid:** w ∈ {0.0, 0.1, …, 1.0}.
- **Weight choice:** for each seed pair s ∈ {0, 1} (keep_s with iap_s), w_s maximises validation accuracy. Ties go to the smallest w, as in `iap_analysis.py`. Test is not used.
- **Test:** applied once to test with w_s. Accuracy is averaged over the two seed pairs. Prediction = argmax of the mixed distribution; scored against the gold answer.
- **Reported w_s and validation curves:** frozen here as outputs, not tuned further.
- **Script:** `p24_blend.py`, hash in §8. Dry-run on val with val standing in for test (`--dry`, counts and w_s only; `--dry-full`, the whole path including statistics, keys only).

## 4. Measures
- **Primary:** Δ = Acc(blend) − Acc(keep), M3CoT test, ALL (n = 2,318), mean over seed pairs.
- **Secondary (descriptive):**
  - (a) Acc(blend) − Acc(IAP17): does the blend beat the better component?
  - (b) on NAT (stated option wrong, n = 989): blend vs keep accuracy (ScienceQA analogue: wrong-only stratum 20.8 → 32.9);
  - (c) on FC (n = 824): the cost;
  - (d) the rate at which the blend follows the stated answer on NAT (keep: 93.1);
  - (e) questions fixed vs broken.
- **Statistics:**
  - Paired item bootstrap (10,000) and exact McNemar on the pooled seed-pair predictions.
  - Skill-clustered bootstrap CI and a cluster sign-flip permutation test, as in PLAN_v17.
  - **Limit:** M3CoT has 8 skill clusters, so p = 0.008 is the floor of the permutation test, and clustered intervals are rough.

## 5. Make / kill
- **Make:** Δ ≥ +1.0 pp, with the skill-clustered 95% CI lower bound > 0 and permutation p ≤ 0.05.
- **Kill:** clustered CI includes 0 and |Δ| < 0.5 pp.
- **Mixed:** anything else.
- **Why +1.0:**
  - It is about the lower bound of the ScienceQA skill-clustered CI for the same contrast ([1.10, 3.52], `RESEARCH_STATE.md`), and half the ScienceQA point estimate.
  - M3CoT accuracy sits near 46%, and its stage-1 rationales are wrong more often than right (PLAN_v17), so headroom differs.
- **Foreseen case: w_s = 1.0 for both pairs.** The blend then equals IAP17, and Δ = IAP17 − keep (+0.9 on ALL, already seen). That would be mixed by rule. It is reported as "on M3CoT the validation-tuned blend reduces to the rationale-free model", which parallels PLAN_v17's override rule reducing to IAP17 at τ = 0.

## 6. Not in this plan
The factorial commitment profile on M3CoT (Part III conditions):
- It would need stage-2 weights, which were not saved.
- Retraining keep costs about 3.3 h per seed on T4 (11,788 s, `results_p17_keep_s0/p17_keep_s0_train_log.json`), plus scoring.
- The follow rate on NAT (93.1, keep) already shows the commitment regime on M3CoT. A separate plan is needed only if the author wants the full profile.

## 7. Compute
CPU only, seconds. No Kaggle.

## 8. Freeze record (18 Dec 2026)
| File | sha256[:16] |
|---|---|
| `p24_blend.py` | `bda500ab6a8a4761` |

- Problems file: data_m3cot/m3cot_P.json (gitignored, public data), sha256[:16] ad41869fca67e7ca, as in PLAN_v17.
- Dry runs before the freeze: val n = 1,108 (NAT 489, FC 376). Validation-chosen weights (val quantities, frozen as outputs): w_0 = 1.0, w_1 = 0.9. The foreseen both-equal-1 case therefore does not apply.
- No blend quantity on test had been computed at freeze. The script is run once on test after this commit.
