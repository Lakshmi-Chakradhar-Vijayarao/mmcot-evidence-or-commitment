# PLAN_v16 (H16): question-only override rule vs the reliability-trained reader (frozen 2026-12-09, before the test run)

## Why
- The 9 Dec exploratory analysis (`results/EXPLORATORY_item_selectivity_9Dec.md`, not pre-registered) found:
  - trained readers' departures follow conflict between the stated answer and the question-only answer;
  - a trivial override rule beat Rnat on F by +2.9 [0.8, 5.2].
- That rule had two advantages a fair test must remove:
  - a 3-seed IAP20 majority (an ensemble);
  - thresholds looked at on test.
- PLAN_v16 removes both: one IAP20 seed per rule, and τ chosen on validation only.
- Parts B and D (F-38, F-39) say what the trained reader learns. H16 asks whether learning it beats a fixed rule that uses the same conflict signal explicitly.

## Rule (fixed now)
- Applies to questions whose released MM-CoT base rationale states exactly one option K. The `RI.split_mmcot` rule reproduces test F and K exactly (1,965 / 1,965).
- Per IAP20 seed s ∈ {0, 1, 2}: answer IAP20_s's top option if it differs from K **and** p_s(top) − p_s(K) ≥ τ_s; otherwise answer K.
- **τ_s** is chosen on **validation** to maximise accuracy on val-F:
  - grid {0, 0.1, …, 0.9, 0.95, 0.99, 0.999};
  - ties go to the larger τ;
  - val-F uses the released val rationales (`predictions_ans_eval.json`, sha256 prefix `5044e5e88f179072`, read by range request from the same release zip; its test twin is byte-identical to ours).
- Chosen in the code check: τ = 0.7, 0.95, 0.95. Only τ and set sizes were printed (val-F 1,896, val-NAT 265); no accuracy or contrast was shown.
- Rule accuracy per question = mean over the 3 single-seed rules (accuracy averaged, no voting).

## Comparators (existing outputs, unchanged)
- **Rnat** (PLAN_v15 Part B, s0 and s1; the reliability-trained reader). Primary.
- IAP20 alone (s0–s2) and keep (PLAN_v12) as secondaries.

## Primary contrast and label
- Δ = rule − Rnat, accuracy on test F (n = 1,965); skill-clustered 95% CI; cluster permutation p.
- Labels:
  1. **"rule beats trained reader":** lower bound > 0.
  2. **"trained reader beats rule":** upper bound < 0.
  3. **"no detectable difference":** otherwise.

## Predictions (committed now)
- **"rule beats trained reader".**
- Δ on F between +1 and +4 pt.
- NAT: rule − Rnat ≥ +5 pt.
- FC: rule − Rnat > −1.5 pt.
- rule − IAP20 alone on F: positive point estimate (no CI claim).

## Kill
- "trained reader beats rule" or "no detectable difference".
- The exploratory advantage is then attributed to ensembling and test-set selection.
- The item-selectivity finding (departures follow question-only conflict) is unaffected; it is descriptive.

## Secondary (descriptive)
- NAT and FC contrasts.
- rule − IAP20 and rule − keep.
- Override rates.
- Validation accuracy by τ.
- ALL test (n = 4,241): non-F questions have no stated answer, so the rule answers with IAP20 there; rule − Rnat on ALL.

## Limits (stated in advance)
- The rule needs a second, rationale-free model (IAP20), which the trained reader does not. So H16 compares a two-model system with one model, not equal compute.
- One stage-1 model; ScienceQA only.
- τ is chosen on val-F, which uses MM-CoT's released val rationales.

## Execution
- No GPU. `p16_analysis.py` runs once on test.
- The `--dry` mode (val in place of test, accuracies suppressed) was run once as a code check.

## Frozen hashes
| File | Hash |
|---|---|
| `p16_analysis.py` | `6f34caad6b2a4da4` |
