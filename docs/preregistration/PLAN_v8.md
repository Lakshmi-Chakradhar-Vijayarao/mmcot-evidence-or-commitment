# PLAN v8: cross-architecture arm (end-to-end VLM), pre-registration

**Frozen 2026-11-15 before any Kaggle run; committed to git before execution.**

## Question
Parts III and V describe how MM-CoT's separately trained answer stage uses its rationale. Under the same protocol, does an end-to-end instruction-tuned VLM behave the same way when it reads its *own* rationale?

Prior work reports that modern VLMs often ignore rationale content when the image is present (Yamaguchi et al., CVPR 2026, RED). This arm is a replication under our protocol, not a discovery (`PLAN_v3.md` deviation 4).

## System
- **Model:** Qwen2-VL-2B-Instruct, fp16, T4.
- **Images:** from HF `derek-thomas/ScienceQA` (test split), which matches the pid_splits order on 4,241 of 4,241 questions. Processor min/max pixels: 256·28² / 512·28².
- **Contamination:** whether its training data include ScienceQA is undocumented (`NOVELTY_MATRIX.md`). The no-rationale accuracy (NONE) is reported beside the other results.
- **Rationales:** the model writes its own (greedy, ≤ 256 new tokens). It is instructed to end with "Therefore, the answer is (X)."
- **Scoring:** the edited rationale is prefilled as the assistant turn, followed by `\nFinal answer: (`. Option probabilities are the softmax over the next-token logits of the option letters. NONE prefills only `Final answer: (`.

## Conditions
- **Part III set** (`RI.build(system="vlm")`, splitter `split_vlm`: the commitment is the sentence containing "answer is (X)"): ORIG, E_ONLY, C_ONLY, E+C_SWAP, E+T_TEXT(_OTHER), E+T_HENCE, E+T_CHOICE, E+T_LETTER(_OTHER), EF+C, EF_ONLY, PERM, PERM+T_LETTER, FOREIGN_SAME, FOREIGN_DIFF.
- **PLAN_v5 battery:** B_NEG, B_MENTION, B_END_PLAIN, B_CFIRST, B_TWOC_XN, B_TWOC_NX, B_EMPTY_CWRONG, B_EF_CWRONG. Same texts, without the "Solution:" prefix.
- **VLM only:**
  - NONE: no rationale;
  - NO_IMAGE: own rationale, image removed;
  - IMG_SWAP: own rationale, another image question's image (seed 0);
  - ORIG_ALL: own rationale on all questions.

## Hypotheses
- **P8.1** (from PLAN_v3 P5): the VLM is **not** in the commitment regime, S_C < 50%. We do not predict whether it falls in the evidence or the ignored regime; the PLAN_v3 regime rules decide.
- **P8.2** (direction not predicted): I_R_none = Acc(ORIG) − Acc(NONE), and I_R = Acc(ORIG) − Acc(FOREIGN_DIFF).
- **P8.3:** unlike MM-CoT's answer stage, the VLM uses the image. On image questions, accuracy with its own rationale drops when the image is removed (NO_IMAGE) or swapped (IMG_SWAP). Test: skill-clustered CI excluding 0, cluster permutation p < 0.05.
- **Battery:** reported with the PLAN_v5 frozen rules and labels, as a descriptive comparison with MM-CoT base and large.

## Statistics
LOCK-2 policy:
- skill-clustered bootstrap CIs;
- cluster permutation tests;
- PLAN_v3 regime rules via `RI.profile`;
- PLAN_v5 labels via `battery_analysis.analyse("vlm")`.

## Stopping rules
- **Parse rate.** If fewer than 70% of generated rationales contain "answer is (X)", stop. This is reported as a protocol failure, with no interpretation.
- **Prefill instrument.** On F, ORIG's argmax must equal the rationale's own committed letter on at least 90% of questions. Otherwise the prefill protocol is invalid and no profile is interpreted.

## Frozen code (SHA-256 prefixes)
| File | Hash |
|---|---|
| `vlm_arm.py` | `0931c23fbc41d413` | amended by deviation 1; frozen value `bd42372ff101c6c3` (commit 9caa475)
| `vlm_analysis.py` | `bb657c20247bec60` |
| `build_vlm.py` | `ca86cbe3878d9514` |
| `p8_vlm.ipynb` | `36dd9f7affc1e0df` | amended by deviation 1; frozen value `7d1b195e7b4ace40` (commit 9caa475)
| `battery_analysis.py` | `7607946e703222cc` |
| `rationale_interventions.py` | `edddb1c84157052f` |
| `battery.py` | `bc512388c32b938c` |

## Disclosure before freezing
- **CPU smoke tests, run before freezing** (6 questions in total, bfloat16, short outputs).
- **Test 1 found two bugs.**
  - The instruction's placeholder "(X)" was copied literally, and the outputs were too long.
  - An empty factorial set crashed the battery builder.
- **Both were fixed before freezing:**
  - the instruction now asks for at most three sentences, ending in a sentence of the form "Therefore, the answer is (B).";
  - there is a guard against an empty set.
- **Test 2 (2 questions):** both rationales parsed; ORIG prefill followed the model's own letter 2/2; E+T_TEXT_OTHER followed X 2/2; B_NEG did not.
- These outcomes were seen before freezing. They are a pilot, not evidence.

## Deviations (operational, logged during execution)
1. **2026-11-16 09:00 IST, out-of-memory crash; batch size only.** The first run (account 2, pushed 2026-11-15 21:58) crashed about 3 minutes in, on its first image batch, with no outputs saved. The cause was CUDA out of memory in the Qwen2-VL vision encoder: one attention matrix over 8 images of up to 512×28×28 pixels (6.47 GiB requested on a 14.56 GiB T4). The fix in `vlm_arm.py`:
   - image batches are capped at 4 (`IMG_BS`);
   - if a batch still runs out of memory, it is re-run one question at a time.
   Nothing else changed: the model, prompts, image resolution, greedy decoding, scoring, conditions and analysis are as frozen. Batch composition can change padding, so greedy outputs may differ from a batch-8 run at floating-point level; no batch-8 outputs exist to compare against. No results had been seen. The rebuilt notebook differs from the frozen one only in the embedded `vlm_arm.py`.

2. **2026-11-16 21:00 IST, 12-hour session limit; resumed in two parts.** Run 2 (pushed 08:47) was cancelled by Kaggle at its 12-hour session limit (20:49). It had saved:
   - the greedy rationales (parse rate 0.990; generation took 5,106 s);
   - ORIG_ALL;
   - 13 of the Part III conditions, each about 2,660 s.

   No result was analysed. The remaining conditions are run by `p8_vlm_resume_0.ipynb` and `p8_vlm_resume_1.ipynb`, built by `build_vlm_resume.py` from the frozen notebook. Each adds one cell that restores run 2's greedy rationales and ORIG_ALL (tested byte-identical), skips the 13 conditions finished in run 2 by name, and runs every second remaining condition (part k). Embedding all 20 saved files made a 3 MB notebook that Kaggle rejected (HTTP 400). Nothing is regenerated. The run-2-only instrument printout is guarded; the instrument check itself runs in the analysis. Model, prompts, images, scoring and analysis are unchanged. Run folders: `results_vlm/run1_oom`, `run2_timeout`, `run3_part0`, `run3_part1`.
3. **2026-11-16 21:50 IST, third account.** Accounts 1 and 2 had reached the weekly quota, so both resume parts run on a third Kaggle account. The notebooks are identical to the committed ones, with the same accelerator.

## Outcome (analysis run once, 2026-11-17, `results/vlm_results.json`)
- **Stopping rules passed.** Parse rate 0.990 (≥ 0.70). The prefill follows the rationale's own letter on 98.1% of F (≥ 90%). F covers 4,198 questions (99.0%).
- **Overall accuracy:** 58.2% with its own rationale, 55.0% with none, and 58.0% with its own rationale but no image.
- **P8.1 REJECTED.** The VLM is in the commitment regime under the PLAN_v3 rules. S_C = 74.2%, battery skill CI [69.1, 78.9], against the predicted < 50. U_E = +0.1 [−0.8, 1.0] and CR = −17.8. Removing its stated answer costs nothing; a wrong one is followed.
- **P8.2 (no direction predicted):**
  - I_R_none = +3.2 pp (rationale vs none);
  - I_R = +14.1 pp (own vs a foreign rationale).
- **P8.3 NOT CONFIRMED.** On image questions, with its own rationale:
  - removing the image drops accuracy by +0.5 pp (CI [0.04, 1.10], p = 0.072);
  - swapping the image drops it by +0.6 pp (CI [−0.05, 1.27], p = 0.109).
  - Neither meets "CI excludes 0 and p < 0.05". Once it has written a rationale, the VLM, like MM-CoT's answer stage, makes little use of the image.
- **Battery (PLAN_v5 labels, descriptive):**
  - name "mixed";
  - negation respected (+1.2 pp, n.s.);
  - mention pull +25.5;
  - position +14.9 ("partly position-dependent");
  - no order preference (R_last 47.5%);
  - evidence resists the wrong statement (−15.6 vs empty evidence).

| % picking the wrong option X (battery set) | MM-CoT base | MM-CoT large | Qwen2-VL-2B (own rationale) |
|---|---|---|---|
| E + "Therefore, the answer is X." (S_C) | 91.0 | 93.5 | **74.2** [69.1, 78.9] |
| "The answer is X." + E | 79.5 | 79.7 | 52.2 |
| E + "The answer is not X." | 16.9 | 6.1 | 7.2 |
| E + "X is sometimes confused with the answer." | 45.3 | 26.5 | 31.5 |
| Wrong stated answer alone | 97.6 | 97.4 | 89.7 |

- **Scope:**
  - **Self-continuation.** The VLM reads its own rationale as a prefilled assistant turn and was instructed to end with "Therefore, the answer is (X)", so following that sentence is partly self-consistency of a continuation. This differs from MM-CoT's separately trained answer stage, and from the RED setting (Yamaguchi et al., 2026), which this arm does not replicate.
  - **Single model.** One 2B model; its ScienceQA contamination is undocumented.
