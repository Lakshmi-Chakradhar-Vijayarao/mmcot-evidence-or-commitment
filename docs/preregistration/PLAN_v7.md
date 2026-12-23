# PLAN v7 (LOCK-5): ten-sample self-consistency vs the rationale-free blend, pre-registration

**Frozen 2026-11-15, 15:15 IST, before any run. Committed to git before execution.**

## Question
Part IV ranked MM-CoT's answers by the rationale-free blend's confidence: AURC 0.027, against 0.079 for Part II's three-sample self-consistency. That baseline was weak: K = 3, T = 1.0, and 58.7% of questions had identical samples. Is the blend still a better abstention signal than a fair K = 10 self-consistency baseline?

## Design
- **Sampling.** Released MM-CoT base stage 1 (decoder-cache patch), K = 10 ancestral samples per question, seed 0. Every sample is scored by the released answer model B (option scoring).
- **Temperature.** Chosen on a fixed random 500-question validation subset (seed 0) from T ∈ {0.5, 0.7, 1.0}, by lowest validation AURC of `pm`; ties go to the higher T. The test set is touched once, at the chosen T.
- **Signals.** All rank the *same answers*, B's greedy answers aB:

  | Signal | Definition |
  |---|---|
  | blend (primary comparator) | p_mix(aB), with p_mix ∝ p_MM^(1−w) · p_IAP^w and w = 0.7 from PLAN_v4 |
  | SC pm K = 10 (primary SC signal) | mean over {greedy, 10 samples} of p(aB) |
  | SC vote K = 10 | share of samples whose argmax = aB |
  | SC pm K = 3 (same T) | the first 3 samples only |
  | own | B's own confidence |

## Primary hypothesis H8
D = AURC(blend) − AURC(SC pm K = 10), with a skill-clustered bootstrap 95% CI (5,000 resamples).

| CI | Label |
|---|---|
| upper bound < 0 | "blend better" |
| lower bound > 0 | "SC better" |
| otherwise | "no detectable difference" |

**Also reported:**
- accuracy at 80% and 90% coverage;
- the same comparison against SC vote;
- costs:
  - inference: SC generates about 10 rationales and runs 11 answer-stage scorings per question; the IAP runs 1 scoring;
  - total: the IAP's one-off training of about 10,400 s.

## Frozen code (SHA-256 prefixes)
| File | Hash |
|---|---|
| `phase7.py` | `552114baddff6329` |
| `sc_analysis.py` | `099d324e81aa5450` |
| `p7_sc.ipynb` | `0818fc8965427edb` |
| `build_phase67.py` | `1c04c7abfeaf2cbc` |

## Checks
- **Greedy answers.** B's greedy answers in this run must match PLAN_v4's MM-CoT base answers on ≥ 99.5% of questions.
- **Part II reproduction.** If T = 1.0 is chosen, the first 3 samples should reproduce Part II's samples (same seed scheme). The agreement rate is reported.

## Claim rule
"The independent model provides better abstention than rationale self-consistency" is allowed only if H8 = "blend better". In every case the cost comparison must be stated alongside.

## Deviations (operational, logged during execution)
1. **2026-11-15 21:25 IST, quota.** Account 1 reached Kaggle's 30-hour weekly GPU limit before this run could start, so it was deferred. No code changed.

## Outcome (analysis run once, 2026-11-16, `results/sc_results.json`)
- **Checks passed.** Greedy answers match Part IV's MM-CoT base answers on 100%. T* = 1.0 was selected on validation, and its first 3 samples reproduce Part II's samples (100%).
- **H8: "blend better".** AURC 0.0273 (blend) vs 0.0572 (SC probability-mean, K = 10). D = −0.030, skill CI [−0.044, −0.017].

| Signal | AURC | Accuracy at 80% coverage | Accuracy at 90% coverage |
|---|---|---|---|
| Blend (one IAP pass) | 0.027 | 95.2 | 91.6 |
| SC probability-mean, K = 10 | 0.057 | 93.8 | 90.1 |
| SC vote, K = 10 | 0.064 | 93.4 | 90.1 |
| SC probability-mean, K = 3 | 0.079 | 93.0 | 89.9 |
| MM-CoT's own confidence | 0.121 | 87.3 | 87.5 |

- **Against SC vote:** D = −0.037 [−0.059, −0.021].
- **Cost:**
  - SC at K = 10 generates about 641 rationale tokens and runs 11 answer-stage passes per question (about 9,000 s on the test set);
  - the blend runs 1 extra answer-stage pass, after training the IAP once (about 10,400 s).
- **Limits:**
  - T* fell on the edge of the pre-registered grid (0.5 / 0.7 / 1.0), so a higher temperature might help SC;
  - one dataset, base model;
  - the blend weight is tuned on validation.
