# PLAN_v17 result: M3CoT replication (run once, 2026-12-10; `results/p17_results.json`)

- Script `p17_analysis.py` = frozen in amendment 2 (f6ec104, hash b16ff96e16c7eb66); run once on test.
- An earlier call stopped on an ambiguous file match before computing anything (execution note, a955b59).
- Same FLAN-Alpaca-base MM-CoT pipeline, rebuilt on M3CoT (train 7,859 / val 1,108 / test 2,318):
  - stage 1: full model plus 2-fold cross-fit;
  - stage 2: keep / Rnat / Rfix × seeds 0, 1;
  - IAP17 (question-only direct answer) × seeds 0, 1.
- All six stage-2 runs were verified: code hash, executed cells, and in-job Rfix counts identical to the audited ones.

## Test sets
F = full stage-1 rationale states exactly one option: 1,813 of 2,318. NAT = stated option wrong: **989** (55% of F). FC = right: 824.

## Accuracy on test (%; mean over seeds)

| Reader | NAT (989) | FC (824) | F (1,813) | ALL (2,318) |
|---|---|---|---|---|
| keep (trained on gold rationales) | 3.7 | 97.7 | 46.4 | 45.8 |
| Rfix (out-of-fold, wrong stated answers corrected) | 2.6 | 97.6 | 45.8 | 45.4 |
| **Rnat** (out-of-fold, as generated) | **31.3** | 63.7 | 46.1 | 45.8 |
| IAP17 alone (no rationale) | 31.7 | 65.8 | 47.2 | 46.7 |
| rule (τ = 0 on val, so = IAP17 on F) | 31.7 | 65.8 | 47.2 | — |

- With blank image features on NAT: Rnat 28.4, Rfix 2.6.
- Rate at which each reader follows the stated answer on NAT: keep 93.1, Rfix 93.2, Rnat 44.9.

## Contrasts (Δ pt [95% skill-clustered CI], cluster-permutation p)

On M3CoT `skill` = topic, which has only **8 clusters** on F and NAT. p = 0.008 is therefore the floor of the sign-flip test: 2/2⁸, reached when all 8 clusters agree in sign. Bootstrap intervals from 8 clusters are rough, hence the lopsided CIs.

| Contrast | NAT | FC | F | ALL |
|---|---|---|---|---|
| **E = Rnat − Rfix** (H17d, primary: NAT) | **+28.8 [22.2, 45.4]**, p = 0.008 | −33.9 [−51.5, −27.1] | +0.3 [−1.4, 3.1] | +0.4 [−1.0, 2.5] |
| Rnat − keep (H17b: NAT) | +27.6 [21.7, 42.7], p = 0.008 | −34.0 [−51.2, −27.1] | −0.4 [−1.7, 2.0] | 0.0 [−1.2, 3.2] |
| Rfix − keep | −1.2 [−2.9, −0.3] | −0.1 [−1.2, 0.9] | −0.7 [−1.4, −0.1] | −0.4 [−1.5, 2.0] |
| rule − Rnat (H17r: F) | +0.4 [−13.5, 8.4] | +2.1 [−4.2, 13.5] | **+1.2 [−1.8, 2.7]**, p = 0.48 | +0.9 [−1.1, 2.4] |

### Fallback decomposition on NAT (H17c; reference = IAP17 seeds 0, 1)

| Reader | Observed | Predicted by fallback | Residual [CI] | Departure rate | Label |
|---|---|---|---|---|---|
| **Rnat** | 31.3 | 22.1 | **+9.3 [4.1, 19.4]** | 55.1 | **exceeds fallback** |
| Rfix | 2.6 | 2.0 | +0.6 [0.0, 1.0] | 6.8 | fallback explains |
| keep | 3.7 | 2.3 | +1.4 [0.5, 1.9] | 6.9 | exceeds fallback (68 departures) |

## Against the committed predictions

| Hypothesis | Predicted | Observed | Verdict |
|---|---|---|---|
| **H17d** (primary) | "exposure drives recovery"; Rfix NAT ≤ 5; Rnat NAT 10–32 | **"exposure drives recovery"**, E = +28.8 [22.2, 45.4]; Rfix 2.6; Rnat 31.3 | **held** |
| H17b | "recovers"; keep NAT ≤ 5 | "recovers", +27.6 [21.7, 42.7]; keep 3.7 | held |
| H17c | Rnat "fallback explains" | **"exceeds fallback"**, +9.3 [4.1, 19.4] | **failed** |
| H17r | "no detectable difference"; rule F 45–50, Rnat F 42–52 | "no detectable difference", +1.2 [−1.8, 2.7]; rule 47.2, Rnat 46.1 | held |

## Reading

1. **Exposure to wrong stated answers drives recovery: replicated on a second dataset (F-39).**
   - The size is about the same as on ScienceQA: E = +28.8 here vs +27.8.
   - It is a training effect. Rfix, trained on the same out-of-fold rationales with the wrong commitments corrected, recovers almost nothing (2.6). A gold-trained reader recovers almost nothing too (3.7).
   - Under the amendment-2 Rfix edit, Rfix still sees the same evidence text; only the stated answer differs.
2. **On M3CoT, recovery is paid for on the right stated answers.**
   - Rnat loses 33.9 pt on FC, and its F accuracy (46.1) equals keep's (46.4) and Rfix's (45.8).
   - On ScienceQA the same reader kept FC at 95.1, so recovery was nearly free.
   - This is consistent with the training mix: Rnat's out-of-fold training rationales state a wrong answer in 56.7% of stated cases here, against 18.9% for the ScienceQA Rnat (P15B). A reader trained on that mix discounts the rationale broadly; the mix as cause was not tested.
   - Exploratory, computed after the analysis on the same outputs: Rnat departs from the stated answer 1.5× as often on NAT as on FC (55.1 vs 36.3), against 7.7× on ScienceQA. It agrees with the same-seed IAP17 on 63.8% of F, against 71.0% agreement between the two IAP17 seeds (and 72.1% between the two Rnat seeds). Rnat is close to a question-only reader here.
3. **Rnat exceeds the fallback (H17c failed).**
   - Its NAT accuracy is 9.3 pt above what departing at its rate and then answering like IAP17 would give.
   - This repeats the ScienceQA Part B secondary result (Rnat +4.9 above fallback), not F-37, which was for crossfit: the prediction followed F-37, and the secondary was the better guide.
   - Exploratory: with blank image features Rnat's residual is +9.0 (observed 28.4, predicted 19.3), about the same as with real images (+9.3), so the excess does not come from the image.
4. **The override rule adds nothing on M3CoT (F-40 does not carry over, as predicted).**
   - Stated answers are worse than question-only answers on val, so τ = 0, and the rule reduces to IAP17. IAP17 is level with Rnat on F (+1.2, n.s.).
   - No reader in this set beats the question-only model on F or ALL.

## Limits
- One stage-1 model per fold; two seeds per arm; one architecture family (FLAN-Alpaca-base MM-CoT).
- Only 8 skill clusters: p values sit at the test's floor, and the intervals are rough. The borderline results are the least secure: H17c (lower bound 4.1), keep "exceeds fallback" [0.5, 1.9], and Rfix − keep [−2.9, −0.3]. H17d is at the floor with all clusters agreeing in sign.
- M3CoT stage-1 rationales are wrong more often than right, which is outside the ScienceQA regime. Effects on F are therefore bounded by IAP17.
- The Rfix edit was changed in amendment 2, before any stage-2 run, after an audit of training rationales. The frozen letter-only edit would have left wrong option text in 40% of corrected commitments.
- One test-set number of IAP17 (seed 0 overall test accuracy) was seen at download before predictions were set (execution note, 9 Dec 14:00).
