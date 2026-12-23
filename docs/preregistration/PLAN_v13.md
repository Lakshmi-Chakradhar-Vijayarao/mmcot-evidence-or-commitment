# PLAN v13: do the PLAN_v12 readers recover natural rationale errors? (Part A, CPU, frozen) + cross-fitting design (Part B, draft)

**Part A frozen 2026-11-23, before any of its numbers were computed. Committed to git before `p13a_analysis.py` is run.**
**Part B is a design draft. It is NOT frozen and does not run until it is rewritten as its own frozen plan.**

## Prior-art position (checked 2026-11-23, primary sources)
- **Chua et al. 2024, *Bias-Augmented Consistency Training* (arXiv 2403.05518, v3).**
  - BCT trains on prompts carrying a biasing feature, with the CoT the model wrote on the unbiased prompt as the target (§2.2).
  - Two of its nine biases are close to our S_C conflict:
    - "Wrong Argument" inserts "reasoning that supports a wrong answer choice";
    - "Post Hoc" places a wrong answer in the model's own turn.
  - BCT reduces biased reasoning, with a small accuracy cost.
  - It does not test removing the cue from training data, encoder-decoder or multimodal readers, two-stage rationale→answer pipelines, or pretraining vs fine-tuning origin.
- **Wang et al. 2023, SCOTT (2305.01879)** already trains on counterfactual "So the answer is <wrong>" rationales (NOVELTY_MATRIX).

**Consequence for wording:**
- The PLAN_v12 **corrupt arm is a known method** (BCT- / SCOTT-style counterfactual augmentation) applied to the answer stage of a two-stage pipeline. It is never to be claimed as a new fix.
- **What stays ours:**
  1. **The diagnosis.** Gold training rationales always state the gold answer, so copying is optimal in training and fails only on generated rationales.
  2. **The remove-vs-corrupt dissociation across readers.** Removal is an effect in the MM-CoT reader but only partial in a decoder; corruption is an effect in both, at fixed accuracy.
  3. **Where the following comes from** (pretraining vs fine-tuning; not yet tested).
  4. **Recovery of natural errors** (this plan).
- **"Stop Reasoning!" (Wang et al. 2402.14899)** only notes that the restated answer is "the key information to infer the answer from the rationale". It proposes attacks only, and no training intervention.

## Part A: natural-error recovery from existing PLAN_v12 outputs (CPU only)

**Question.** The corrupt arm cuts following of a *constructed* wrong stated answer from about 95% to 12–14%. Does it also recover the *natural* errors? These are the test questions whose released MM-CoT base stage-1 rationale states a wrong option. This measures recovery when stage 1 is wrong. [redacted: private correspondence]

**Why existing data answers it.**
- Every PLAN_v12 run scored the full test set on the released base stage-1 rationales (`*_test.json`).
- The natural-error set and each rationale's stated option are fixed in `results_ri_base/out/ri_base_meta.json` (`F`, `target.ORIG`). That is the same set as `stated_answer_agreement_exploratory.py` (n = 273, released stage 2 recovers 1.1%) and `z4_natural_exploratory.py`.
- No new run is needed.

**Populations (fixed before computing):**
- **NAT:** F questions where the stated option ≠ gold (expected n = 273).
- **NAT_EG:** NAT questions where the released base reader's evidence-only answer (`results_ri_base/out/ri_base_E_ONLY.json`) is gold (expected n = 46). These are the questions where the evidence could support recovery.
- **NAT_IMG:** NAT questions with an image. This is only a proxy for image-dependent errors, not a "misread" label (none exists yet; see Part B).
- **Offset sets:**
  - FC: F questions whose stated option is gold;
  - OUT: test questions outside F.

**Measures.** Per reader (mm: seeds 0–1, dec: seeds 0–2), per arm:
- per-question accuracy (argmax = gold), averaged over seeds;
- per-question follow rate (argmax = stated option), averaged over seeds.

Differences are arm minus keep, paired by question. Skill-clustered bootstrap CI and cluster permutation p are computed with `battery_analysis.cl_boot` / `cl_perm`, as in PLAN_v12.

**Primary hypothesis H13a (per reader): corrupt minus keep, accuracy on NAT.**

| Label | Rule |
|---|---|
| **recovers** | Δ ≥ +10 pp, CI lower > 0 and p < 0.05 |
| **no recovery** | \|Δ\| < 5 pp and p ≥ 0.05 |
| **partial** | anything else |

**Secondary (no gate):**
- corrupt minus keep on NAT_EG and NAT_IMG;
- follow-rate Δ on NAT;
- remove minus keep on NAT (Z4 at rate 1.0 earlier showed 0.0);
- accuracy Δ on FC and OUT (where the overall accuracy cost is paid).

**Predictions (committed now):**
- **Follow rate on NAT:** corrupt falls from about 98% (keep) to 60–85% in mm. In dec it falls less, given dec's higher S_NOVEL.
- **Accuracy on NAT:** rises from about 1% to 5–15%.
  - Expected label: **partial** in both readers.
  - Reason: in most natural errors the evidence also points away from gold. Only 46 of 273 have evidence-only = gold for the released reader. A reader that stops copying the stated answer then follows wrong evidence.
- **NAT_EG:** recovery is larger, +20 to +50 pp.
- **FC:** small loss, −1 to −3 pp, from abandoning correct stated answers. This loss pays for the gain, which keeps the overall Δ ≈ −0.5.

**What each outcome means for Part B:**
- **recovers:**
  - Suppressing copying alone recovers natural errors.
  - [redacted: private correspondence]
  - Part B must then beat corrupt, not keep.
- **partial / no recovery, with NAT_EG ≫ NAT:**
  - Recovery is evidence-limited. The remaining errors need a source other than the rationale: the image or the question.
  - Part B must show that any extra recovery disappears when the image is blanked. Otherwise it is not image use.
- **no recovery, even on NAT_EG:**
  - Constructed-conflict suppression does not transfer to natural errors.
  - That is a limitation to report. It also weakens the corrupt result's practical value.

**One analysis:** `p13a_analysis.py` (hash recorded at commit) is run once.

## Part B (DRAFT, not frozen): cross-fitted stage-2 training and image-misread recovery

**Idea.**
- Train the answer stage on stage-1 rationales generated *out of fold* for its own training questions. K = 5 folds: stage 1 is trained on 4/5 of train and generates for the held-out 1/5.
- The answer stage then sees rationales with realistic error rates (about 14% wrong) during training, instead of gold rationales that are always right.
- Gold rationales make copying optimal. Cross-fitted rationales make it costly on the wrong 14%. That pressures the reader toward the question and the image.

**Arms (to be fixed in the frozen version):**
- keep (gold);
- corrupt (PLAN_v12);
- crossfit;
- crossfit + corrupt.

**Primary measure:** recovery on image-misread natural errors. Because stage 2 currently ignores the image (image blank/swap −0.18 / −0.14, n.s.), any recovery claimed as image use must vanish under image blank.

**Open design items before freezing:**
1. **Image-misread label.** The user rates the rationales in NAT_IMG blind to all model outputs: does the rationale misdescribe the image? A rater sheet is generated from the rationale, question and image only. It is separate from the pending 164-row sheet.
2. **Stage-1 cost.** 5 stage-1 trainings (base) plus 5 generation passes. Measure the runtime on one fold before the full set.
3. **Make/kill** (to be confirmed):
   - Make: recovery on image-misread ≥ 10 pp above the better of keep and corrupt, with CI excluding 0, no accuracy cost (±1.5 pp), and the gain falling by at least half under image blank.
   - Kill: recovery within 3 pp of corrupt.
4. **Untuned-decoder S_C** (pretraining vs fine-tuning origin of following): its own small gated plan. It is about 0.5 GPU-h and inference only.

## Frozen code (Part A)
| File | SHA-256 prefix |
|---|---|
| `p13a_analysis.py` | `de9625ca7201465b` |

Smoke test before freezing: run on randomised stand-in labels (output not inspected beyond exit status and set sizes), result file deleted.

## Part A2 (added 2026-11-23, frozen before computing): does the existing C2 reader recover natural errors?
**Why it fits here:**
- C2 is the released MM-CoT base answer model trained further on *validation-split* rationales generated by the released stage 1, which never trained on that split. Those are out-of-sample rationales with realistic errors, so C2 is a one-fold, small-data relative of Part B's cross-fitting.
- C0 is the matched control: the same continued training on gold train-format rationales.
- Five seeds of both exist (`results/out`, `results_seeds`, `results_seeds34`, `preds_{C0_trainformat,C2_generated}_s{0..4}__BASE.json`). These are test predictions on the same released base rationales as Part A, so the same sets apply.
- Earlier result (REPORT E2, a different set, "rationale names only a wrong option", n = 322): C0 about 21%, C2 28.6–35.1%.

**Readout:** the generated answer is parsed with `mmcot_mismatch.extract`. A parse failure counts as wrong and not-following.

**H13b (primary): C2 − C0, accuracy on NAT.**
- Per-question accuracy is averaged over the 5 seeds. Differences are paired by question, with skill-clustered CI and cluster permutation p.
- Labels follow H13a: **recovers** / **partial** / **no recovery**.

**Secondary:** NAT_EG, NAT_IMG, FC, OUT; follow-rate Δ on NAT.

**Comparison with the PLAN_v12 corrupt arm:** descriptive only. The base models differ (continued training from the released model vs training from FLAN-Alpaca).

**Prediction (committed now):**
- NAT accuracy: C0 about 1–3%, C2 5–15% (label **partial**).
- NAT follow rate: falls from about 97% to 80–92%.
- NAT_EG: +10 to +30.
- FC: −1 to −3.

**Reading:**
- If C2 ≈ corrupt (gain under 10 pp), neither unreliable-statement training nor out-of-sample-rationale training at this scale recovers natural errors. Part B's full-train cross-fitting is then the remaining test of the idea.
- If C2 reaches **recovers**, out-of-sample rationales do something constructed corruption does not. Part B becomes a scale-up of a working effect.

Script: `p13a2_analysis.py`, run once.

Frozen: `p13a2_analysis.py` `062f3a82e89b41f1` (smoke-tested on randomised stand-in labels; output not inspected beyond exit status).

## Part B FROZEN (2026-11-23, before any Part B run; supersedes the draft above)

**Hypothesis.**
- The MM-CoT answer stage copies the stated answer because its training rationales are gold, and therefore always right.
- Training it on out-of-fold stage-1 rationales, which are wrong at a realistic rate, makes copying costly. This should raise recovery on natural rationale errors beyond what constructed corruption achieves.

**Why existing data cannot answer it.** C2 (Part A2, +8.6 pp) used only about 4.2k validation rationales and continued from the released checkpoint. No reader has been trained from scratch on out-of-sample rationales for the whole training split.

### Design
- **Folds:** `phase13.split_train`, training split halves stratified by subject, seed 0 (6,362 / 6,364).
- **Stage 1, `p13s1_f{k}`:**
  - FLAN-Alpaca-base + fusion, official QCM-E format;
  - official base recipe: lr 8e-5, batch 8, output length 512, fp32;
  - trained on half 1−k, then greedy generation for half k.
- **Epoch rule (fixed now, applied to the smoke measurement):**
  - E = min(20, ⌊(10.5 h − T_gen − 0.4 h) / T_epoch⌋), where T_epoch = s/step × 796 and T_gen = s/item × 6,364.
  - The official base model used 20 epochs on the full training split, so E is a stated deviation.
  - The fold models are expected to be weaker than the released stage 1.
- **Stage-1 failure rule:** a fold run fails if the share of its out-of-fold rationales stating a wrong option exceeds 40%. The released model's rate on test is 13.9%. On failure, Part B stops and is reported as failed.
- **Stage 2, `p13mm_crossfit_s{0,1}`:**
  - PLAN_v12 MM-CoT-reader recipe: 10 epochs, lr 5e-5, batch 8, best of even epochs on validation with the released generated rationales.
  - Every training question's rationale is its out-of-fold rationale in the test-time format, and the target is gold.
  - Scored on test with real and with blank image features, plus all PLAN_v12 conditions.
- **Comparators (existing outputs, same recipe and the same test rationales):** PLAN_v12 mm keep s0/s1 and corrupt s0/s1.
- **Sets:** Part A's NAT / NAT_EG / NAT_IMG / FC / OUT, plus NAT_IMG_MISREAD (NAT_IMG items the user rates **M** on the blind sheet `rater_audit/misread_audit_blind.csv`). The misread analysis runs whenever the ratings exist; ratings are not a launch gate.

### Hypotheses and decision rules
Per-question values are averaged over 2 seeds, with skill-clustered CI and cluster permutation p.

| ID | Comparison | Rule |
|---|---|---|
| **H13c (primary)** | crossfit − keep, accuracy on NAT | recovers / partial / no recovery (H13a rule) |
| **H13d** | crossfit − corrupt, accuracy on NAT | "beats corrupt" if Δ > 0 and CI lower > 0 |
| **No accuracy cost** | crossfit − keep, accuracy on all test | CI within ±1.5 pp |
| **H13e (image use)** | NAT_IMG crossfit real − blank | "image used" if the drop is ≥ half of crossfit's NAT_IMG gain over keep and its CI lower bound is > 0 |

- **MAKE** = H13c "recovers" AND beats corrupt AND no accuracy cost.
- **KILL** = \|crossfit − corrupt\| < 3 pp on NAT. Cross-fitting then adds nothing over constructed corruption.
- **Secondary:** NAT_EG, FC, OUT; follow rates; S_C, S_NOVEL and G_FOLLOW, crossfit vs keep; out-of-fold stage-1 error rate; NAT_IMG_MISREAD accuracy for all three arms (descriptive).

### Predictions (committed now)
- **Out-of-fold stage-1 wrong-stated share:** 18–30%, higher than the released model's 13.9%, because each fold trains on half the data.
- **NAT accuracy for crossfit:** 10–25%.
  - Δ vs keep: +9 to +24 (H13c partial or recovers).
  - Δ vs corrupt: +3 to +18.
- **FC:** −1 to −4.
- **Overall accuracy:** within ±1.5 of keep.
- **S_C:** falls from 94 to 50–85. The crossfit reader never trained on correct evidence paired with a wrong stated answer, so it should fall less than under corrupt (12).
- **H13e:** I predict "image used" is **false**: under blank images crossfit keeps more than half of its NAT_IMG gain, so the gain comes from question and text priors, not the image. Stage 2 ignored the image in every earlier test.

### Runs and budget
| Run | Count | GPU-h each |
|---|---|---|
| `p13s1_smoke` (engineering, not analysable) | 1 | ≈0.5 |
| `p13s1_f0`, `p13s1_f1` | 2 | ≤ 10.5 by the rule |
| `p13mm_crossfit_s0`, `_s1` | 2 | ≈7 |

- Stage 2 starts only after both folds pass the failure rule. Its notebooks read the s1 kernels' outputs as kernel inputs.
- Out of memory in the smoke run → batch 4 with gradient accumulation 2 (same effective batch), logged as a deviation.

### One analysis
`p13b_analysis.py` runs once, after all four analysable runs exist. It is re-run once more, unchanged, only to add NAT_IMG_MISREAD when the ratings arrive.

### Tests before freezing (CPU, transformers 4.30.2)
- `tests/test_phase13.py` checks:
  - the halves partition the training split and are stratified;
  - s1 trains, saves and generates for exactly the held-out half;
  - s1 resumes generation without retraining;
  - s2 rejects missing rationales and writes test, test_IMG_blank and every PLAN_v12 condition;
  - blank images change scores.
- `p13b_analysis.py` was run on a scratch copy with stand-in outputs (crossfit = copies of corrupt; out-of-fold rationales = gold solutions; random ratings). It reproduces Part A's corrupt numbers, and gold rationales come out 0.4% wrong.

### Frozen code (Part B)
| File | SHA-256 prefix |
|---|---|
| `phase13.py` | `80f28b69b3570359` |
| `build_phase13.py` | `0c01648ada2fc02a` |
| `p13b_analysis.py` | `cd733faa5ba530d5` |
| `test_phase13.py` | `688b4416374f8247` |
| `p13s1_smoke.ipynb` | `d574f2b00c2094d2` |
| `p13mm_crossfit_s0.ipynb` | `ac9688c3c9f411e8` |
| `p13mm_crossfit_s1.ipynb` | `27334905b4293b93` |

`p13s1_f0.ipynb` / `p13s1_f1.ipynb` are built by `build_phase13.py s1 --epochs E` after the smoke run, and their hashes are added as an amendment before they run.

## Amendment 1 (23 Nov, before any Part B result): stage-1 gradient accumulation

The first timing run (`p13s1_smoke`, Kaggle Tesla T4, 14.6 GiB) ran out of GPU memory in the first stage-1 training step at batch 8 (input 512, output 512, fp32). No rationale, weight or analysable output was produced.

Change: `phase13.s1` now trains with micro-batch 2 and 4 accumulation steps (effective batch 8). Optimiser steps per epoch, learning-rate schedule (linear decay over the same total steps), lr 8e-5, output length 512 and epochs rule are unchanged; the only difference from the official recipe is that the loss is averaged per micro-batch before summing over the 4 micro-batches. Stage 2 (`s2`) is unchanged. `seconds_per_step` in the smoke job is still per effective batch of 8, so the epoch rule applies as written.

Re-verified with `tests/test_phase13.py` (ALL PASS). Superseding hashes (the launcher uses the last listed hash for each file):

| file | sha256[:16] |
|---|---|
| `phase13.py` | `01d4af806dda2079` |
| `p13s1_smoke.ipynb` | `e7b4e5c6d67196bc` |
| `p13mm_crossfit_s0.ipynb` | `2062ae91315774a3` |
| `p13mm_crossfit_s1.ipynb` | `9b22d43bd036e206` |

## Amendment 2 (23 Nov, before any Part B result): fold epochs from the timing run

Timing run (`p13s1_smoke` v4, Tesla T4): seconds_per_step 0.878, gen_seconds_per_item_upper 0.498, peak 6.3 GiB.
T_epoch = 0.878 x 796 = 699 s; T_gen = 0.498 x 6,364 = 3,170 s (0.88 h).
E = min(20, floor((10.5 h - 0.88 h - 0.4 h) / 699 s)) = min(20, 47) = **20** (the official recipe).

| file | sha256[:16] |
|---|---|
| `p13s1_f0.ipynb` | `ac78fc59ea25b4da` |
| `p13s1_f1.ipynb` | `25dc5d0031a8380c` |

## Amendment 3 (23 Nov, before any Part B result): compute account only

Kaggle account <account-2> reached its 30 h weekly GPU quota after `p13s1_f0` completed (6,362 out-of-fold rationales). With the user's authorisation, the remaining PLAN_v13/v14/v10 jobs run on the primary account (Kaggle user <account-3>) with the same frozen notebooks (hashes unchanged). Fold 0's rationale file is attached to the cross-fitting jobs as a private dataset (`mmcot-p13s1-f0-out`) instead of kernel output; the job cell finds it by the same file name. No setting of any experiment changes.

## Stage-1 check (24 Nov, before any cross-fitted reader exists)

Both folds trained 20 epochs (3.52 h / 3.47 h on a T4) and generated every held-out rationale (6,362 + 6,364 = 12,726 = all training questions). The frozen failure rule (code identical to `p13b_analysis.py` lines 32–43) gives: 5,683 rationales state exactly one option (44.7%); of these, **19.2%** state a wrong option, below the 40% failure line. **Stage 1 passes; cross-fitting proceeds.** Copies: `results_p13s1/`.

## Amendment 4 (24 Nov, before any cross-fitted reader exists): compute account only

Both earlier accounts reached the 30 h weekly GPU quota. With the user's authorisation the cross-fitting jobs and the PLAN_v14 M3CoT resume run on Kaggle user <account-4>, with the same frozen notebooks (hashes unchanged). Both folds' rationale files are attached as private datasets (`mmcot-p13s1-f0-out`, `mmcot-p13s1-f1-out`); the job cell finds them by file name. A first `p13mm_crossfit_s0` push without these inputs (launcher argument error) cannot produce output and is superseded by the next version. No experiment setting changes.
