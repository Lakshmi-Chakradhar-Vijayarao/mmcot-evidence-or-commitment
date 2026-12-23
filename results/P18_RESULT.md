# PLAN_v18 result: training wrong-share dose on M3CoT (run once, 2026-12-12; `results/p18_results.json`)

- **Script:** `p18_analysis.py`, hash `274e2c3c15453255`, equal to the frozen hash (9980349). Run once, after all four runs were verified. Stdout in `results/p18_run_stdout.txt`.
- **Runs:** D19 and D38 × seeds 0 and 1 (Kaggle, 10–12 Dec).
  - Each run's `phase17.py` and `phase18.py` hashes equal the frozen ones, and its executed code cells equal the frozen notebook.
  - Arm stats equal the local build.
- **Endpoints:** Rfix and Rnat are the PLAN_v17 outputs, unchanged.
- **Sets:** F = 1,813; NAT (stated option wrong) = 989; FC (stated option right) = 824.
- **CIs:** skill-clustered 95%. M3CoT has only 8 skill clusters, so p = 0.008 is the floor.

## Accuracy and departures (%, mean of 2 seeds)

| Arm | Wrong share in training | NAT | FC | F | Departure NAT | Departure FC | Ratio | Agree with IAP17 (F) |
|---|---|---|---|---|---|---|---|---|
| Rfix | 0% | 2.6 | 97.6 | 45.8 | 6.8 | 2.4 | 2.79 | 55.4 |
| **D19** | 19.0% | **6.1** | **91.7** | 45.0 | 14.0 | 8.3 | 1.68 | 57.3 |
| **D38** | 38.0% | **14.0** | **84.4** | 46.0 | 26.4 | 15.6 | 1.69 | 59.5 |
| Rnat | 56.7% | 31.3 | 63.7 | 46.1 | 55.1 | 36.3 | 1.52 | 63.8 |
| IAP17 (question only) | — | 31.7 | 65.8 | 47.2 | | | | |

## H18a (primary): "dose sets operating point" — CONFIRMED

| Contrast | NAT | FC | F |
|---|---|---|---|
| **D19 − Rnat** | **−25.2 [−43.3, −18.3]**, p = 0.008 | **+28.0 [21.1, 46.4]**, p = 0.008 | −1.0 [−4.7, 0.5], p = 0.29 |
| D38 − Rnat | −17.3 [−29.7, −12.6], p = 0.008 | +20.7 [16.7, 32.7], p = 0.008 | −0.1 [−2.8, 1.1] |
| D19 − D38 | −7.9 [−13.6, −5.6], p = 0.015 | +7.3 [4.2, 13.7], p = 0.031 | −1.0 [−2.1, −0.1], p = 0.11 |
| D19 − Rfix | +3.5 [2.0, 4.4], p = 0.031 | −5.9 [−8.9, −4.0], p = 0.008 | −0.7 [−2.1, −0.2], p = 0.048 |
| D38 − Rfix | +11.4 [9.4, 16.0], p = 0.015 | −13.2 [−19.9, −10.4], p = 0.008 | +0.2 [−1.2, 1.2] |

- The means are monotone across Rfix → D19 → D38 → Rnat: FC falls, NAT rises.
- F accuracy stays within about 1 point across the four arms; D19 is slightly lower (D19 − Rfix −0.7 [−2.1, −0.2]; D19 − D38 −1.0 [−2.1, −0.1]).
- In items, D19 − Rnat gives up about 249 recovered NAT questions for about 231 FC questions, so recovery and FC trade roughly one for one.

## H18b: dose arms vs the question-only frontier at matched FC

The frontier is the PLAN_v16 rule on IAP17 test probabilities, with τ matched per IAP17 seed to each arm's FC accuracy.

| Arm | Matched τ (seed 0 / 1) | FC gap | Frontier NAT | Arm NAT | Residual [CI], p | Label |
|---|---|---|---|---|---|---|
| Rfix | 0.999 / 0.999 | +0.5 | 4.8 | 2.6 | −2.2 [−8.0, 0.4], p = 0.31 | on frontier |
| **D19** | 0.781 / 0.907 | +0.1 | 10.5 | 6.1 | **−4.4 [−12.8, −0.9]**, p = 0.061 | **below frontier** |
| **D38** | 0.437 / 0.539 | +0.1 | 16.6 | 14.0 | −2.6 [−10.3, 5.1], p = 0.49 | on frontier |
| Rnat | 0.0 / 0.0 | −2.1 | 31.7 | 31.3 | −0.4 [−8.4, 13.5], p = 0.90 | on frontier (matched at the τ = 0 floor) |

- No arm is above the frontier.
- D19's label comes from the bootstrap CI. The sign-flip p (0.061) does not reach 0.05, so with 8 clusters "below frontier" is a weak call. Read it as "at or slightly below the frontier".

## Predictions vs outcome

- **H18a "dose sets operating point":** held. Monotone means: held.
  - D19 FC 91.7 is inside the predicted 80–93. **D19 NAT 6.1 is below the predicted 8–20.**
  - D38 FC 84.4 is inside 70–85. **D38 NAT 14.0 is just below the predicted 15–28.**
  - Recovery fell faster with the dose than I predicted; FC behaved as predicted.
- **H18b "on frontier" for both:** D38 held. **D19 missed:** it came out "below frontier" by the CI rule, although its −4.4 lies inside the ±5 points I named.
- **Departure ratio** (descriptive, predicted 1.4–2.2): held at 1.68 (D19) and 1.69 (D38). ScienceQA's Rnat had 7.7 at a nearly identical 18.9% mix.

## Reading

1. **The training mix sets the operating point; M3CoT's question-only signal sets the trade-off.**
   - Lowering the wrong share moves the reader along one curve: fewer departures, higher FC, lower NAT.
   - At every dose the reader sits on or slightly below the curve a question-only override traces.
   - So the PLAN_v17 FC cost is the price of the 56.7% mix on a dataset whose question-only answers barely separate wrong stated answers from right ones. The mix does not unlock better selection.
2. **The mix sets the size of the FC cost; within M3CoT, lowering it does not raise selectivity.**
   - **Main evidence (within M3CoT):** at every dose the reader sits on or below the question-only frontier, and that frontier's departure ratio is about 1.7 at every threshold (val 1.6–1.9, computed before the plan). Lowering the mix moves the reader along the frontier; it does not lift it off.
   - **Consistent with this, but not proof:** at the ScienceQA mix (19%), the M3CoT reader departs 1.7× more on NAT than FC, against 7.7× on ScienceQA. That comparison does not isolate the data. D19 reaches 19% by editing 2,255 commitment sentences, so their bodies still argue for a wrong option, whereas ScienceQA's 18.9% was natural. The stage-1 model and training size (7,859 vs 11,636) also differ.
   - This revises the F-41 note "consistent with but not tested as the cause". The mix causes the size of the FC cost; within M3CoT it does not cause the low selectivity.
3. **No mix beats question-only on F.** F is 45.0–46.1 for the four readers, and IAP17 is 47.2. On M3CoT, training on natural wrong rationales buys recovery only by giving up right answers in equal measure.
4. **Fit with earlier results.**
   - ScienceQA's dose curve (R0 / Rhalf / Rnat, PLAN_v15 Part B) moved NAT 2.4 → 15.4 → 29.9 at an FC cost of only 4.8. A better question-only frontier on ScienceQA (its direct-answer model is far stronger) would explain this, but that frontier has **not been computed**; this is an inference, not a test. *(Update 13 Dec: computed as an exploratory analysis, `EXPLORATORY_sqa_frontier_13Dec.md` / F-43. ScienceQA's frontier ratio is 9.9–23.4, and Rnat sits below it by −16.1.)*
   - Under PLAN_v17, H17c found Rnat above the fallback model by +9.3. The frontier comparison here puts Rnat at −0.4. The two use different comparators: the fallback model assumes departures independent of question-only correctness, while the frontier lets departures follow question-only confidence. Rnat's NAT accuracy is consistent with departures that follow question-only confidence. That does not show the mechanism: Rnat agrees with IAP17 on only 63.8% of F (IAP17 seed-to-seed 71.0%), and it is matched at the τ = 0 floor with FC 2.1 points below the rule, so it sits at or just below IAP17 rather than cleanly on the frontier.

## Limits
- One architecture family, two seeds per arm, one dataset for the dose.
- With 8 clusters, CIs are coarse and p has a floor of 0.008. D19 "below frontier" is borderline (p = 0.061).
- The frontier is built from one question-only model (IAP17). A stronger question-only model would move the frontier, not the arms.
- The val frontier that shaped H18b was computed before freezing and is disclosed in PLAN_v18.
- Dose subsets come from one permutation (seed 18).
- The dose arms reach lower wrong shares by editing commitment sentences (bodies unchanged), so they are not the same kind of training distribution as a natural low-error mix. This limits the cross-dataset comparison in Reading 2.
