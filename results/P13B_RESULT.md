# PLAN_v13 Part B result: cross-fitted reader (run 1 of 2; `results/p13b_results.json`)

- Script `p13b_analysis.py`, hash `cd733faa5ba530d5` = frozen; run once on complete outputs (2026-11-29).
- Per PLAN_v13, it is re-run once, unchanged, only to add NAT_IMG_MISREAD when the misread ratings exist.
- Inputs: crossfit s0/s1 vs PLAN_v12 MM-CoT-reader keep/corrupt s0/s1, all on the released MM-CoT base test rationales.
- Labels come from ScienceQA `problems.json`. CIs: skill-clustered 95%.
- Out-of-fold stage-1 training rationales: 12,726; 44.7% state a single option; 19.2% of those state a wrong one.

## Pre-registered outcome
- **Which measure is primary:** the frozen hypotheses table (PLAN_v13, Part B) makes H13c on all NAT primary. The draft section's "image-misread recovery" became a descriptive secondary (NAT_IMG_MISREAD). It is filled in by run 2, once the ratings exist.
- **H13c, primary: crossfit − keep, accuracy on NAT (n = 273): recovers.**
  - Accuracy 1.1% → 31.1%; Δ **+30.0 pt [18.5, 40.6]**.
- **H13d, beats corrupt:** yes. +24.7 pt [10.3, 36.7] over corrupt (6.4%).
- **No accuracy cost overall:** yes. ALL +0.42 [−0.56, 1.46].
- **MAKE** met; **KILL** not met.
- **H13e, image used:** no.
  - Crossfit with the real image minus crossfit with a blank image, on NAT: +2.0 [−1.1, 6.0].
  - On NAT_IMG: +2.8 [−1.6, 8.1].
  - The recovery is therefore not image use.

## By set (accuracy %, mean over seeds)

| Set | n | keep | corrupt | crossfit | crossfit − keep | Follow rate keep → crossfit |
|---|---|---|---|---|---|---|
| NAT | 273 | 1.1 | 6.4 | 31.1 | +30.0 [18.5, 40.6] | 98.0 → 61.7 |
| NAT_EG | 46 | 6.5 | 20.7 | 32.6 | +26.1 [14.3, 37.8] | 93.5 → 65.2 |
| NAT_IMG | 197 | 0.0 | 4.6 | 35.3 | +35.3 [20.6, 47.3] | 98.7 → 54.8 |
| FC | 1,692 | 99.8 | 97.9 | 95.6 | −4.2 [−7.1, −1.8] | |
| OUT | 2,276 | 85.7 | 85.6 | 86.0 | +0.3 [−0.8, 1.5] | |
| ALL | 4,241 | 85.9 | 85.4 | 86.3 | +0.4 [−0.6, 1.5] | |

PLAN_v12 measures, crossfit vs keep:
- S_C: 94.1 → 54.4 (−39.7 [−45.1, −34.5]).
- S_NOVEL: 81.9 → 41.3 (−40.6).
- G_FOLLOW: 94.9 → 52.9 (−42.1).

## Exploratory checks (not pre-registered; run after the frozen analysis)

| NAT by number of options | n | keep | crossfit | rationale-free IAP20 (3 seeds) |
|---|---|---|---|---|
| 2 | 100 | 3.0 | 31.0 | 56.0 |
| 3 | 131 | 0.0 | 38.2 | 51.7 |
| 4 | 38 | 0.0 | 10.5 | 40.4 |
| all | 273 | 1.1 | 31.1 | 50.9 |

- **Not a binary-choice artefact.** When crossfit departs from the stated wrong option on a 3-option question, it picks the gold answer 76.9% of the time (n = 130 departures; chance is 50%).
- **A model that never reads a rationale does better on these questions:** 50.9% vs 31.1%. The recipes differ: crossfit has 10 epochs on the PLAN_v12 reader recipe, IAP20 has 20 epochs on PLAN_v10. So this is context, not a matched comparison. Crossfit recovers part of the gap between following and ignoring the rationale. The FC cost (−4.2) is the price of that partial distrust.

## Reading
1. Constructed-conflict training (corrupt) recovers +5.3 on natural errors. Training on the model's own out-of-fold rationales, which are sometimes wrong but internally consistent, recovers +30.0 at no net accuracy cost. The training distribution of rationale errors matters more than the size of the constructed conflict.
2. The recovery does not come from the image: on image questions, the gain with a blank image is about the same (real − blank +2.8 [−1.6, 8.1]). It comes from the reader learning when not to trust a stated answer, using the question and options.
3. It does not reach the rationale-free model's 50.9% on NAT. Whether it helps image misreads specifically awaits the ratings.

**Limits:**
- One stage-1 model (MM-CoT base); 2 seeds.
- n = 273 natural errors (46 in NAT_EG).
- NAT_IMG is a proxy until rated.

## Corrections (added 8 Dec 2026, from the 1 Dec proposal audit; the numbers above are unchanged)
1. **Cross-fitted reader training is prior art.** Zhu et al. (2024, NAACL; arXiv 2311.09612, "Efficient End-to-End Visual Document Understanding with Rationale Distillation") train the answer stage on 3/6-fold cross-fitted student rationales "to recover from potential errors". Jackknifing is a standard technique (e.g. Agić & Schluter, 2017).
   - What is new here is evidence, not a method: recovery measured on the model's own natural-error subset, compared head-to-head with BCT-style constructed-conflict training, with separate follow rates.
   - Zhu et al. report no faithfulness or reliance measures and no error-subset results.
2. **Format matching is a live alternative explanation.**
   - The crossfit reader trains on rationales that match the test distribution: about 41 words, no lecture, 19% stating a wrong option.
   - The keep reader trains on gold rationales: about 143 words, a lecture in 84% of cases, 0.5% wrong.
   - So "training on realistic errors" (Reading 1) is not separated from "training on the test-time format". Reading 1 should be read as: *training on out-of-fold rationales, which differ in both error rate and format*.
   - Separating the two would need a format-matched gold arm. That is not run, and not planned without a new pre-registration.
