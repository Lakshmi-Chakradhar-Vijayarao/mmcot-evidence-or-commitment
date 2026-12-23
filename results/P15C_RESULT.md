# PLAN_v15 Part C result: fallback decomposition (run once, 2026-12-08; `results/p15c_results.json`)

- Script `p15c_analysis.py`, frozen hash (amendment 1) recorded in PLAN_v15; existing outputs only.
- NAT: n = 273 natural errors (the rationale states one option, and it is wrong).
- Fallback reference: IAP20 base, 3 seeds.

| Reader | Departs from stated (%) | Observed acc | Predicted by fallback | Residual [95% skill CI] | Label |
|---|---|---|---|---|---|
| keep | 2.0 | 1.1 | 1.1 | 0.0 | too few departures |
| remove | 1.8 | 1.1 | 1.1 | 0.0 | too few departures |
| Z4 rate 1.0 | 1.7 | 1.1 | 1.1 | 0.0 | too few departures |
| C0 | 2.2 | 1.1 | 1.1 | 0.0 | too few departures |
| corrupt | 7.5 | 6.4 | 5.3 | +1.2 [0.1, 2.8] | exceeds fallback |
| C2 | 12.9 | 9.7 | 6.2 | +3.5 [1.1, 5.5] | exceeds fallback |
| **crossfit** | **38.3** | **31.1** | **27.1** | **+4.0 [−0.4, 7.9]** | **fallback explains** |

On image questions (NAT_IMG, n = 197): crossfit 35.3 vs 30.9 predicted, +4.4 [−1.7, 9.5], fallback explains. C2 exceeds fallback (+3.9 [0.7, 6.3]).

## Against the committed predictions
- **H15c (primary), crossfit "fallback explains": held.**
  - The question-only reference predicts 27.1 of the 31.1 points, or 87%.
  - Kill (crossfit "exceeds fallback") not met. The residual's CI just includes 0.
- **C2 "fallback explains": failed.** It exceeds fallback by 3.5 pt.
- **Corrupt "fallback explains / too few departures": failed.** It has 20 expected departures and exceeds fallback by 1.2 pt.
- keep, remove, Z4: "too few departures", as predicted.

## Reading
1. **Where an answer stage departs from a wrong stated answer, it mostly lands where a rationale-free model would.** This holds for every reader with enough departures: fallback predicts 83–87% of corrupt and crossfit accuracy, and 64% of C2's.
    - Recovering natural errors at the answer stage therefore mostly means **not reading** the rationale on those items. It does not mean reading it better.
2. **A small residual remains in every arm that departs** (+1 to +4 pt). It is significant for corrupt and C2. Two readings are possible, and this design cannot separate them:
    - the reader uses some rationale or image information beyond the question;
    - the reader's own question-only knowledge differs from IAP20's (a different model and recipe).
3. **Consequence for stage-1 errors:** where the question alone does not support the answer (IAP20 wrong), the crossfit reader recovered only 12.1%. Errors of that kind need a better stage 1. The image-misread ratings test this directly.

**Limits:**
- p_i is a proxy from a different model.
- 2–5 seeds per reader; NAT n = 273.
- One stage-1 model.
