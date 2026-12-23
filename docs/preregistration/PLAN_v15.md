# PLAN_v15: what an answer stage does when it does not follow a wrong stated answer

Written 2026-12-08, before either analysis below is run. Part C runs on existing outputs (CPU). Part B needs new training runs.

**Background (exploratory, already seen, recorded so it is not mistaken for a result of this plan):**
- On the 273 natural errors (NAT), 81% of the crossfit reader's correct answers fall on questions the rationale-free IAP20 model also gets right.
- On the F set, human evidence with its answer sentence removed gives the keep reader 73.5%, against 88.6% for IAP20 on the same questions. The two models were trained with different recipes.

**Working account under test:**
- The answer stage uses the rationale through its stated answer.
- How far it trusts that answer is set by how reliable rationales were in its training data.
- When it does not follow the stated answer, it falls back on what the question alone supports.

## Part C (H15c): fallback decomposition, CPU, existing outputs

**Readers:** every MM-CoT-reader arm with saved test predictions on the released base test rationales:
- PLAN_v12 keep, remove and corrupt (s0, s1);
- PLAN_v13 crossfit (s0, s1);
- PLAN_v13-A2 C0 and C2 (s0–s4);
- PLAN_v9 Z4 rate 1.0 (s0–s2).

**Set:** NAT as in Part A: rationale states exactly one option, and it is wrong; n = 273.

**Quantities:**
- **Fallback probability** p_i: the share of the 3 IAP20 base seeds (PLAN_v10) correct on question i. This is the question-only reference.
- For reader r, per question, averaged over its seeds:
  - departure d_i = 1[prediction ≠ stated option];
  - correctness c_i.
- **Predicted accuracy** = mean_i(d_i · p_i). **Observed accuracy** = mean_i(c_i).
- **Residual** R_r = mean_i(c_i − d_i · p_i), with a 95% skill-clustered bootstrap CI (`battery_analysis.cl_boot`).

**Labels per reader:**
- CI of R_r includes 0: **"fallback explains"**;
- lower bound > 0: **"exceeds fallback"**, so the reader uses information beyond the question-only reference;
- upper bound < 0: **"below fallback"**, so departures land on wrong options more often than the reference predicts.

A reader with fewer than 10 departures across NAT (mean departure × 273 < 10) is labelled **"too few departures"**.

**H15c (primary): crossfit is "fallback explains".**
- Predictions committed: crossfit and C2 "fallback explains"; corrupt "fallback explains" or "too few departures"; keep, remove and Z4 "too few departures".
- **Kill:** crossfit "exceeds fallback". The account is then wrong about what the reader falls back on.

**Secondary (descriptive):**
- among departures, the share whose answer equals the IAP20 majority answer;
- the same decomposition on NAT_IMG.

**Limit:** IAP20 is a different model (20 epochs, PLAN_v10 recipe). p_i is a proxy for question-only knowledge, not the reader's own.

Script: `p15c_analysis.py`. Its hash is in the table below; it is run once.

## Part B (H15b): training-time rationale reliability at fixed format
Frozen 2026-12-08, before any Part B run, after the Part C result.

**Question.** The crossfit reader recovers natural errors (+30.0 pt, PLAN_v13). Its training rationales differ from keep's gold rationales in two ways: they are sometimes wrong (19% of those stating one option), and they are in the test-time format (short, no lecture). Which of the two produces the recovery?

**Arms.** All arms use the out-of-fold stage-1 rationales (PLAN_v13 Part B) in the test-time format, the frozen PLAN_v13 stage-2 recipe (`phase13.s2`, unchanged) and N = 11,636 training questions. Only the training-question set differs. It is fixed in `results_p13s1/p15_arms.json` (seed 15, sha256 prefix `8937e1c3e372df52`).
- W = the 1,090 training questions whose out-of-fold rationale states exactly one option, and it is wrong.
- **R0:** all training questions not in W. 0% of the rationales that state an option are wrong.
- **Rhalf:** R0 with 545 random W questions swapped in for 545 random non-W questions. 11.1% wrong.
- **Rnat:** a random 11,636 of all training questions. 18.9% wrong, the natural rate.
- Seeds 0 and 1 per arm, so 6 runs. Notebooks `p15_<arm>_s<seed>.ipynb`, built by `build_phase15.py`; wrapper `phase15.py`.

**Comparator:** PLAN_v12 MM-CoT keep (s0, s1): gold rationales, the same recipe.

**Contrasts** (accuracy on NAT, n = 273; per-question means over seeds; skill-clustered 95% CI; cluster permutation p):
- format effect A = R0 − keep;
- reliability effect B = Rnat − R0.

**H15b label, in this order:**
1. **"both contribute":** both CIs have lower bound > 0.
2. **"reliability drives recovery":** B lower bound > 0 and B ≥ 10 pt.
3. **"format drives recovery":** A lower bound > 0 and A ≥ 10 pt.
4. **"small effects only":** either lower bound > 0 but under 10 pt.
5. **"neither (inconclusive)":** otherwise.

**Predictions (committed now):**
- **"reliability drives recovery."**
- NAT accuracy: R0 ≤ 10%; Rhalf 10–25%; Rnat 25–35%.
- A < 8 pt. B ≥ 15 pt.
- Monotone R0 ≤ Rhalf ≤ Rnat.
- FC cost grows with the wrong share.
- Part C carries over: each arm's departures are mostly explained by the question-only fallback.

**Kill for the working account:** "format drives recovery", i.e. R0 recovers natural errors without ever seeing a wrong rationale.

**Secondary (descriptive):**
- the same contrasts on FC and ALL;
- follow rates on NAT;
- the image-blank check on NAT;
- the Part C fallback residual per arm;
- no accuracy cost for Rnat vs keep (ALL CI within ±1.5).

**Known limits, stated in advance:**
- R0 excludes the W questions, which are harder than average. Rnat includes most of them. So B mixes "saw wrong rationales" with "trained on those questions". Rhalf moves both halfway.
- keep differs from R0 in rationale content (gold vs generated) as well as format, so A is the joint format-and-content effect.
- One stage-1 model; 2 seeds.

**Execution:**
- Kaggle accounts <account-2>, <account-3>, <account-4>. These are the PLAN_v10/13/14 accounts; the user approved using them for this line on 8 Dec.
- Two runs per account in parallel.
- Input: a private dataset holding `p13s1_f0_rationales.json`, `p13s1_f1_rationales.json` and `p15_arms.json`.
- `p15b_analysis.py` runs once, after all 6 runs exist.

## Frozen hashes
| File | Hash |
|---|---|
| `p15c_analysis.py` | `ecfe7dc363f623e6` |

**Amendment 1 (2026-12-08, before any run):** `cl_boot` already returns its CI ×100, so the script no longer rescales it. Labels were unaffected (sign tests only). New hash:
| `p15c_analysis.py` | `127baccdf2ddaba4` |

### Part B frozen hashes
| File | Hash |
|---|---|
| `p15b_analysis.py` | `8c6082fcba966c72` |
| `phase15.py` | `5ccd3e87f3fab589` |
| `build_phase15.py` | `97d4b35473039745` |
| `p15_R0_s0.ipynb` | `f1f346561f8f3df4` |
| `p15_R0_s1.ipynb` | `d38076e0213abe70` |
| `p15_Rhalf_s0.ipynb` | `7f98e9477412f6c1` |
| `p15_Rhalf_s1.ipynb` | `5cb01ef225f3a5a9` |
| `p15_Rnat_s0.ipynb` | `663a5b204bf84609` |
| `p15_Rnat_s1.ipynb` | `e0764628ae828d78` |

**Dry run before freezing:** with crossfit outputs standing in for all three arms, the analysis reproduces crossfit (NAT 31.1, FC 95.6, ALL 86.3) and labels the identical-arm case "format drives recovery", as it should.

**Execution note (2026-12-08 12:30):** `mmcot-p15-r0-s0` v1 on <account-2> was cancelled by Kaggle while queued (CANCEL_ACKNOWLEDGED, before it started). A CLI re-push at 12:30 was refused (session limit of 2), so no new version was pushed by script. By 12:40 the kernel showed RUNNING again (last run 06:58 UTC), and all 6 runs were running. Before analysis, the run's notebook is checked against the frozen hash.

---

## Part D (H15d): wrong stated answers, or the questions they come from? (frozen 2026-12-08, before any run)

**Why.** Part B (F-38) found recovery rises with the share of wrong stated answers in training (B = Rnat − R0 = +27.5 [16.2, 38.0]). Its stated limit: R0 also leaves out the 1,090 W questions, which are harder than average, so B mixes "saw wrong stated answers" with "trained on the W questions". Part D separates the two.

**Arms.** Both arms train on exactly Rnat's 11,636 questions, with the same seeds, recipe and wrapper (`phase15.run`, unchanged). Only the 988 W questions inside Rnat change; every other rationale is byte-identical to Part B. Inputs are built offline by `build_phase15d.py` with the frozen PLAN_v12 helpers.
- **Rfix:** the stated (wrong) option is corrected to the gold option (`phase12._swap_option`).
  - Where the gold option is itself a sentence (ends in "." or contains ";"; 212 items), the commitment becomes "So, <gold option>."
  - Where the swap fails or does not parse to gold (70 items), the commitment is removed, as in Rdrop.
  - Totals: 918 corrected, 70 removed. Stated rationales 5,167 (Rnat 5,237); wrong among them 0%.
- **Rdrop:** the commitment sentence is removed (PLAN_v12 `remove` logic). Removal repeats, at most 5 rounds, while a remaining sentence still commits to a wrong option. Stated rationales 4,252; wrong 0%.
- **Edit audit (before freezing):**
  - Audit 1: 50 random Rfix edits; 10 were garbled, all from two templates (magnetic-force pair comparisons; "neither; their concentrations are the same"). This led to the sentence-option rule above.
  - Audit 2: a fresh 50 non-template edits; no template garbling. Minor article slips ("a appeal") remain.
- **What neither arm removes.** The evidence sentences of W rationales are untouched, and Part C exploratory showed generated evidence is answer-bearing. So:
  - Rfix pairs wrong-leaning evidence with a gold commitment. It may teach "the commitment beats the evidence", which would push Rfix at or below R0.
  - Rdrop keeps wrong-leaning evidence with no commitment, so it still shows the reader unreliable evidence.
  - The two arms bracket the effect from opposite sides. The primary label uses Rfix.

**Contrasts** (accuracy on NAT, n = 273; per-question means over seeds; skill-clustered 95% CI; cluster permutation p):
- **exposure E = Rnat − Rfix** (same questions; differs only in whether the W stated answers are wrong);
- **questions Q = Rfix − R0** (no wrong stated answers in either; differs in whether the W questions are in training).
- By construction E + Q = B = 27.5, so an even split is a live outcome.

**H15d label, in this order:**
1. **"both contribute":** E and Q each have lower bound > 0 *and* Δ ≥ 10 pt. Part B's "both" needed only lower bound > 0. The threshold is added here because E + Q is fixed at 27.5, so two small positive parts would otherwise read as "both".
2. **"wrong-stated-answer exposure drives recovery":** E lower bound > 0 and E ≥ 10.
3. **"questions drive recovery":** Q lower bound > 0 and Q ≥ 10.
4. **"small effects only":** either lower bound > 0 but the rules above not met.
5. **"neither (inconclusive)":** otherwise.
- In the script the label strings are "both contribute", "exposure drives recovery", "questions drive recovery", "small effects only", "neither (inconclusive)".

**Predictions (committed now):**
- **"wrong-stated-answer exposure drives recovery."**
- NAT accuracy: Rfix ≤ 8%; Rdrop ≤ 12%.
- E ≥ 20 pt. Q < 5 pt.
- FC: Rfix ≥ 99.0; Rdrop ≥ 98.0.
- Follow rate on NAT: Rfix ≥ 90%.

**How Rdrop is read (committed now; descriptive):**
- Rfix ≈ R0 and Rdrop ≈ R0: exposure to wrong *stated answers* drives recovery.
- Rfix low, Rdrop high (Rdrop − Rfix lower bound > 0 and ≥ 10): wrong-leaning *evidence* without a commitment is enough to teach distrust.
- Both ≈ Rnat: the question set drives recovery.

**Kill for F-38's reliability reading:** "questions drive recovery". F-38 then gets a correction note: the Part B dose-response was mostly a question-set effect, not exposure to wrong stated answers. "Both contribute" also gets a note splitting B into E and Q.

**Secondary (descriptive):** contrasts on FC and ALL; Rnat − Rdrop, Rdrop − R0, Rdrop − Rfix; follow rates; the image-blank check on NAT; the Part C fallback residual for Rfix and Rdrop.

**Known limits, stated in advance:**
- Rfix is a mixture (918 corrected, 70 removed). Corrected commitments can contradict their own evidence or definition (for example "The text uses chiasmus, a direct address to an absent person").
- One stage-1 model; 2 seeds. R0, Rnat and keep are reused from Part B and PLAN_v12, not re-run.

**Dry runs before freezing** (stand-in outputs, deleted afterwards, no results file written):
- Rfix = Rdrop = Rnat copies gives "questions drive recovery".
- Rfix = Rdrop = R0 copies gives "exposure drives recovery".
- Both are as they should be.

**Execution:**
- Accounts <account-2> (Rfix s0, Rdrop s0), <account-3> (Rfix s1), <account-4> (Rdrop s1).
- Input: private dataset `<acct>/mmcot-p15d-inputs` holding `p15d_Rfix_rationales.json`, `p15d_Rdrop_rationales.json` and `p15d_arms.json`.
- `p15d_analysis.py` runs once, after all 4 runs exist.

### Part D frozen hashes
| File | Hash |
|---|---|
| `p15d_analysis.py` | `a1ebc004222f70d4` |
| `build_phase15d.py` | `62efa1419a478efb` |
| `build_phase15d_nb.py` | `c5974444f69d4efc` |
| `p15d_Rfix_rationales.json` | `553360d20ea0b2fd` |
| `p15d_Rdrop_rationales.json` | `e29fb6bd483c6893` |
| `p15d_arms.json` | `c05ad4c18314e0b9` |
| `p15_Rfix_s0.ipynb` | `4e670490d56658ad` |
| `p15_Rfix_s1.ipynb` | `c40ab1ca4a0510bc` |
| `p15_Rdrop_s0.ipynb` | `c8ec232a9edb8240` |
| `p15_Rdrop_s1.ipynb` | `aa11f667a57fd3dd` |
