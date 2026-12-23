# Image-misread subset: result (14 Dec 2026)

**Ratings.** The author rated all 262 items on the blind sheet (`rater_audit/misread_audit_rated_rater1.csv`, sha256[:16] bc91162170323a68): 197 natural errors with an image (NAT_IMG) plus 65 hidden controls whose stated answer is right.

| | M | R | N | U |
|---|---|---|---|---|
| NAT_IMG (197) | 178 (90.4%) | 6 | 12 | 1 |
| Controls (65) | 7 (10.8%) | 28 | 28 | 2 |

Most natural stage-1 errors on image questions are image misreads. The controls show the label is not simply "M whenever the item is hard".

## 1. Pre-registered (PLAN_v13 Part B, run 2; `p13b_analysis.py` unchanged since 2bfb961)
Run 2 only adds NAT_IMG_MISREAD. Every run-1 number is reproduced exactly (`results/p13b_results_run1.json` vs `results/p13b_results.json`). The plan treats this subset as descriptive.

| NAT_IMG_MISREAD (n = 178) | keep | corrupt | crossfit | crossfit, image blanked |
|---|---|---|---|---|
| Accuracy | 0.0 | 2.5 | **35.4** | 32.3 |
| Follows the wrong stated answer | 98.6 | 95.8 | 53.9 | |

- crossfit − keep **+35.4 [19.2, 48.3]**, p < 0.001; crossfit − corrupt +32.9 [13.4, 46.7], p = 0.015.
- Real − blank **+3.1 [−1.5, 9.1]**, p = 0.59: not significant.

## 2. Exploratory (`p13b_misread_exploratory.py`, committed in 818deea before running)
| Reader (training wrong share) | MISREAD (178) | Other NAT (95) | MISREAD, image blanked | Real − blank |
|---|---|---|---|---|
| keep | 0.0 | 3.2 | | |
| R0 (0%) | 0.3 | 6.3 | 0.3 | 0.0 |
| Rfix (0%, same questions as Rnat) | 0.0 | 5.8 | 0.0 | 0.0 |
| Rdrop | 0.3 | 6.8 | 0.3 | 0.0 |
| Rhalf (11.1%) | 16.9 | 12.6 | 11.0 | +5.9 [−0.3, 9.8], p = 0.26 |
| Rnat (18.9%) | **32.6** | 24.7 | 29.5 | +3.1 [−6.9, 11.8], p = 0.57 |
| crossfit | 35.4 | 23.2 | 32.3 | +3.1 [−1.5, 9.1], p = 0.59 |
| IAP20 (no rationale, 3 seeds) | 48.5 | 55.4 | | |

- Exposure (Rnat − Rfix) on MISREAD **+32.6 [15.2, 45.2]**, p < 0.001.
- Question-only fallback (PLAN_v15 Part C formula) predicts 26.8 of Rnat's 32.6 (residual +5.8 [0.4, 10.7]) and 30.8 of crossfit's 35.4 (residual +4.6 [−2.2, 10.2]).

**Expectations written before running:** all held.
- Rnat on MISREAD within 10 points of NAT (32.6 vs 29.9).
- keep, R0 and Rfix under 5.
- Exposure CI above 0.
- Rnat real − blank not significant.
- IAP20 at least 40 (48.5), and the fallback predicts most of the recovery (82% for Rnat).

## Reading
- **Image misreads:** training on natural stage-1 errors does recover image misreads, from 0% to about 33–35%, at least as well as other natural errors (the difference between the two subsets is descriptive, not tested).
- **It does not do so by re-reading the image.** Blanking the image changes nothing significant for any reader. Most of the recovery is what a question-only model would answer; Rnat's small residual (+5.8, CI just above 0) matches its NAT residual in PLAN_v15 Part B (+4.9).
- **Readers never exposed to wrong stated answers recover nothing** on misreads (0.0–0.3).
- **Limits:** one rater; misread labels are judgments of the rationale text against the image; 178 items in 18 skill clusters, so CIs are wide; test set reused.
