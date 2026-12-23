# PLAN_v15 Part D result: wrong stated answers, not the questions they come from (run once, 2026-12-09; `results/p15d_results.json`)

- Script `p15d_analysis.py`, hash `a1ebc004222f70d4` = frozen (1a819fa). Run once, after all 4 runs existed; stdout in `results/p15d_run_stdout.txt`.
- Runs: Rfix and Rdrop × seeds 0 and 1 (Kaggle, 8–9 Dec).
  - For each run, the code cells Kaggle executed are identical to the frozen notebook.
  - All 24 outputs per run are present.
  - Logs contain only pip-resolver and nbformat missing-id warnings.
- Rfix and Rdrop train on exactly Rnat's 11,636 questions. They differ from Rnat only on the 988 W rationales: the wrong stated answer is corrected (Rfix) or removed (Rdrop). R0, Rnat and keep are from Part B and PLAN_v12.

## Accuracy (%)

| Arm | Wrong stated answers in training | W questions in training | NAT | NAT_IMG | FC | ALL | Follow rate on NAT | NAT, blank image |
|---|---|---|---|---|---|---|---|---|
| keep (gold) | — | yes | 1.1 | 0.0 | 99.8 | 85.9 | 98.0 | — |
| R0 | 0% | no | 2.4 | 1.8 | 99.9 | 86.7 | 97.3 | 2.0 |
| **Rfix** | 0% (corrected) | yes | **2.0** | 1.0 | 99.9 | 86.3 | 96.7 | 1.8 |
| **Rdrop** | 0% (removed) | yes | **2.6** | 1.8 | 99.9 | 86.4 | 97.1 | 2.0 |
| Rnat | 18.9% | yes | 29.9 | 32.5 | 95.1 | 86.1 | 62.6 | 27.8 |

## Contrasts (Δ pt [95% skill-clustered CI], cluster-permutation p)

| Contrast | NAT | FC | ALL |
|---|---|---|---|
| **exposure E = Rnat − Rfix** | **+27.8 [16.5, 38.3]**, p < 0.001 | −4.8 [−7.9, −2.4] | −0.1 [−1.0, 0.8] |
| **questions Q = Rfix − R0** | **−0.4 [−1.5, 0.4]**, p = 0.76 | 0.0 | −0.4 [−0.8, 0.0] |
| Rnat − Rdrop | +27.3 [16.0, 37.8] | −4.8 [−7.9, −2.4] | −0.3 [−1.1, 0.6] |
| Rdrop − R0 | +0.2 [0.0, 0.7] | 0.0 | −0.2 [−0.6, 0.1] |
| Rdrop − Rfix | +0.5 [−0.3, 1.7], p = 0.51 | 0.0 | +0.2 [−0.2, 0.5] |

The fallback residual is 0.0 for both Rfix and Rdrop: departures are too few to decompose (follow rate about 97%).

## Against the committed predictions
- **H15d label: "wrong-stated-answer exposure drives recovery". Prediction held.** E's lower bound is 16.5 > 0 and E ≥ 10; Q's CI includes 0.
- **Kill ("questions drive recovery") not met.** F-38 stands as stated; no correction note is needed.
- Every numeric prediction held:

  | Prediction | Committed | Observed |
  |---|---|---|
  | Rfix on NAT | ≤ 8 | 2.0 ✓ |
  | Rdrop on NAT | ≤ 12 | 2.6 ✓ |
  | E | ≥ 20 | 27.8 ✓ |
  | Q | < 5 | −0.4 ✓ |
  | Rfix on FC | ≥ 99.0 | 99.9 ✓ |
  | Rdrop on FC | ≥ 98.0 | 99.9 ✓ |
  | Rfix follow rate on NAT | ≥ 90 | 96.7 ✓ |

- **Rdrop, by the committed reading:** Rfix ≈ R0 and Rdrop ≈ R0, so recovery comes from exposure to wrong *stated answers*. Wrong-leaning evidence with no commitment (Rdrop) teaches no distrust.

## Reading
1. **The whole Part B effect is exposure to wrong stated answers.** Training on the harder W questions, with their stated answers corrected or removed, recovers nothing: Q = −0.4, and E alone (+27.8) accounts for all of Part B's B (+27.5). The confound stated in advance in Part B is resolved.
2. **Wrong evidence alone does not teach distrust.** Rdrop keeps the evidence that leans towards the wrong option and removes only the stated answer; it behaves like R0. The reader's trust is about the *stated answer*, consistent with Part C and the 8 Dec exploratory finding that the answer stage uses the rationale through its stated answer.
3. **Corrected-but-contradicted rationales did not make the reader more credulous** (Rfix 2.0 vs R0 2.4, n.s.). The pre-stated risk that Rfix teaches "the commitment beats the evidence" did not show up as a measurable drop.
4. With Parts B and C and the 9 Dec exploratory analysis (`EXPLORATORY_item_selectivity_9Dec.md`):
   - The answer stage takes the rationale's stated answer.
   - Seeing stated answers that were wrong in training teaches it to act on conflict between that answer and its question-only knowledge.
   - When it departs, it lands mostly on its question-only answer.

## Limits
- One stage-1 model; 2 seeds per arm; ScienceQA only.
- Rfix is a mixture: 918 corrected, 70 removed. Some corrected commitments contradict their own evidence.
- The trade-off with FC (−4.8) is untouched by this design.
