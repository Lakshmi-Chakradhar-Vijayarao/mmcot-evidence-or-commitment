# PLAN v9 (Z4): training-distribution dose–response, pre-registration

**Frozen 2026-11-15 17:43 IST, before any run, and before any PLAN_v6 (RMC) result was seen. Committed to git before execution.**

## Question
Gold training rationales are always correct, and 44.8% of them contain a stated-answer sentence that the Part III splitter can find. Is the answer stage's dependence on stated answers *caused* by that training distribution?

## Design
Three arms, identical except for the training rationales:

| Arm | Training rationales | Run |
|---|---|---|
| r = 0 | official gold format | PLAN_v6 RMC seed 0 (not re-run) |
| r = 0.5 | the stated-answer sentence removed from a random half of the 5,702 eligible gold solutions (2,807 removed) | `p9_z4_r05.ipynb` |
| r = 1.0 | removed from all 5,702 eligible solutions | `p9_z4_r10.ipynb` |

- **Removal.** The sentence's last occurrence is deleted from the original solution string, so nothing else changes. Lectures are unchanged. Ineligible solutions (7,024) are unchanged.
- **Recipe** (identical to PLAN_v6): FLAN-Alpaca-base + new fusion; 10 epochs, lr 5e-5, batch 8, seed 0; best of epochs {2, 4, 6, 8, 10} on validation, using the released generated rationales.
- **Test:** the released base stage-1 test rationales. The same profile and battery conditions as PLAN_v6 (Part III F set and X option, PLAN_v5 battery).

## Primary hypothesis H9
Δ = follow-rate under E + "Therefore, the answer is {X}." at r = 1.0 minus r = 0. Paired on the battery set; skill-clustered bootstrap CI; cluster permutation p.

| Result | Label |
|---|---|
| Δ ≤ −10 pp, CI upper bound < 0 and p < 0.05 | "removing stated answers from training reduces answer-statement following" |
| \|Δ\| < 5 pp and p ≥ 0.05 | "no detectable training-distribution effect" |
| otherwise | "partial / inconclusive" |

## Secondary (reported, no gate)
- the accuracy difference between r = 1.0 and r = 0, with CI;
- whether S_C is monotone non-increasing across r = 0, 0.5, 1.0;
- C_ONLY − ORIG and E_ONLY − ORIG per arm;
- negation and mention pulls, the stated answer placed first, R_last.

## Exclusion and stopping rules
- **Failed training.** An arm with best validation accuracy < 75% counts as failed. It is reported and excluded.
- **Missing arms.** If the r = 0 or r = 1.0 arm is missing or excluded, H9 is reported as not analysable.
- **One analysis.** The analysis is run once, after all three arms exist.

## Known limitations (stated in advance)
- **One seed.**
- **The splitter edits only explicit stated-answer sentences.** Option mentions elsewhere in a solution remain, so r = 1.0 is "fewer explicit stated answers", not "no answer information".
- **Removing the sentence also removes training signal.** Accuracy may fall for that reason alone.

## Frozen code (SHA-256 prefixes)
| File | Hash |
|---|---|
| `phase9.py` | `6bd9115b557a0b28` |
| `z4_analysis.py` | `feba922f2621c08d` |
| `build_phase9.py` | `48acacbb1aa16d4e` |
| `p9_z4_r05.ipynb` | `dbc694f825fa5300` |
| `p9_z4_r10.ipynb` | `3f3bb396bd399ad0` |
| `phase6.py` | `3ee34ec440748a2f` |
| `rationale_interventions.py` | `edddb1c84157052f` |
| `battery.py` | `bc512388c32b938c` |
| `battery_analysis.py` | `7607946e703222cc` |

## Deviations (operational, logged during execution)
1. **2026-11-15 21:48 IST, quota.** Account 1 reached Kaggle's 30-hour weekly GPU limit, so the push of the rate-1.0 arm was refused. The arm was pushed on account 2 at 23:03 instead, with the notebook byte-identical to the frozen one. It finished overnight. The rate-0.5 arm has not run yet (quota). No code, data or recipe changed.
2. **2026-11-16 12:35 IST, account.** Account 1 was still at its quota limit, so the rate-0.5 arm was pushed on account 2 when its self-consistency slot freed. The notebook is byte-identical to the frozen one.

## Outcome (analysis run once, 2026-11-16, `results/z4_results.json`)
All three arms completed and none was excluded (best validation 85.48 / 85.29 / 85.00%). Training edits: 2,807 (50%) and 5,702 (100%) sentences removed, 0 not substrings.
- **H9: "removing stated answers from training reduces answer-statement following".** Δ S_C (100% − 0%) = −26.0 pp, skill CI [−33.7, −18.4], cluster permutation p < 0.0001 (0 of 10,000 flips).
- **Secondary:**
  - accuracy Δ = 0.00 pp [−0.33, 0.33];
  - S_C falls monotonically (92.8 → 77.8 → 66.9);
  - every assertion pull shrinks (table below);
  - R_last stays below 50 (35.3 → 38.6 → 39.9), so the first statement is still favoured.

| Measure (base rationales, battery set F_b) | 0% removed (RMC s0) | 50% | 100% |
|---|---|---|---|
| Test accuracy | 85.83 | 85.57 | 85.83 |
| E + wrong stated answer (S_C) | **92.8** | **77.8** | **66.9** |
| Wrong stated answer placed before E | 83.1 | 57.0 | 44.9 |
| E + "X is sometimes confused with the answer." | 40.9 | 14.2 | 13.7 |
| E + wrong letter only | 34.1 | 9.9 | 8.3 |
| E + "The answer is not X." | 8.6 | 1.8 | 2.8 |
| Wrong stated answer alone (empty E) | 98.2 | 92.6 | 85.5 |
| Accuracy cost of deleting C (E_ONLY − ORIG, pp) | −20.2 | −2.7 | −2.3 |

- **Scope:**
  - one seed per arm, though the 26-point effect is about five times the spread across RMC seeds (S_C 90.1–95.3);
  - even at 100% the model still follows a wrong stated answer 66.9% of the time, because answer mentions elsewhere in the solutions remain (a stated limitation);
  - the test-time rationales are unchanged.
