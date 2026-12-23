# PLAN v10: direct-answer model with the paper's full 20-epoch recipe, pre-registration

**Frozen 2026-11-18, before any run. Committed to git before execution.**

## Question
- **What earlier plans found.** A direct-answer model (the IAP, no rationale, same backbone and image features) scores 86.76 ± 0.24% at base over three seeds (PLAN_v4 and v6), against 85.95% for the released two-stage pipeline.
- **Why that isn't conclusive.** Those IAPs were trained for 10 epochs, the paper's recipe uses 20, and there was no large-size run.
- **The tension.** The paper's Table 6 reports "w/o Two-Stage Framework" at 82.62 (base) and 84.56 (large), against 85.31 / 90.45 for the full model.
- **The question.** With the paper's recipe matched, does the direct-answer model still match the pipeline? And is the large result different?

Prior-art check (18 Nov 2026): no published direct-answer baseline with vision features at this accuracy. MC-CoT (arXiv 2311.14109) says only qualitatively that MM-CoT's gain over the no-rationale baseline is limited.

## Recipe: what is matched and what is not
| Item | Paper / official code | PLAN_v10 |
|---|---|---|
| Backbone | FLAN-Alpaca base / large | same (`declare-lab/flan-alpaca-{base,large}`) |
| Vision features | frozen ViT-large (`vit.pth`, 145 × 1024) | same file |
| Captions | InstructBLIP captions appended | same (`instruct_captions.json`) |
| Epochs | "up to 20", best epoch on validation accuracy (`load_best_model_at_end`) | 20; best of {2, 4, …, 20} on validation |
| Learning rate | "selected in {5e-5, 8e-5}" | 5e-5 only |
| Batch size | 8 | effective 8 (see below) |
| Input / output length | 512 / 64 | 512 / 64 |
| Optimiser | HF Trainer AdamW, linear decay, wd 0.01 | same settings (`mmcot_mismatch.finetune`, re-implemented resumably) |
| Answer readout | generation, then answer extraction | option scoring (same instrument as every earlier plan) |
| Hardware | 8 × V100 32 GB | 1 Kaggle GPU (16 GB) |

The official large-model README commands say `--epoch 50 --bs 4` on 4 GPUs. That conflicts with the paper's "up to 20 epochs, batch size 8". We follow the paper and report the conflict as a limitation.

**Batch configuration (fixed rule, applied automatically at the start of each run).** The first configuration in (8, 1), (4, 2), (2, 4), (2, 4 + gradient checkpointing) that trains 4 optimiser steps on the longest training inputs without running out of CUDA memory. Pairs are (batch, accumulation), so the effective batch is always 8. The chosen configuration is saved and reused in every later session.

**Sessions.** Training stops at a 10-hour wall-clock budget, saves a checkpoint at an optimiser-step boundary, and the same notebook resumes it in a new Kaggle session.
- The checkpoint holds the model, optimiser, scheduler and RNG state.
- The data order is `random.Random(seed + epoch)` and the LR schedule spans all 20 epochs.
- Tested on CPU (`test_phase10_resume.py`, `test_phase10_dryrun.py`): a run paused after every step and a run paused mid-epoch both give weights and predictions bit-identical to an uninterrupted run, and identical to `mmcot_mismatch.finetune`.
- On GPU, resuming keeps the same schedule and data order. It is not guaranteed bitwise identical.
- Test predictions are scored whenever validation improves. Selection is by validation only.

## Runs
| Notebook | Size | Seed | Expected sessions |
|---|---|---|---|
| `p10_base_s0.ipynb` | base | 0 | 1 (10-epoch runs took 3.2 h) |
| `p10_base_s1.ipynb` | base | 1 | 1 |
| `p10_base_s2.ipynb` | base | 2 | 1 |
| `p10_large_s0.ipynb` | large | 0 | 2–4 (set by the measured speed) |

## Primary hypothesis H10 (one per size)
Δ = accuracy(direct-answer model) − accuracy(released pipeline), in pp, on the 4,241 test questions. Both are read with the same option-scoring instrument: `results_iap/out/mm_{base,large}_test.json`, 85.95 / 90.45%.
- **Base:** per-question correctness averaged over the three seeds, minus the pipeline's.
- **Large:** one seed.
- **Statistics:** skill-clustered bootstrap CI and cluster permutation p (`battery_analysis.cl_boot`, `cl_perm`).

| Result | Label |
|---|---|
| Δ ≥ −1.0 pp | "no detectable rationale benefit" |
| Δ ≤ −3.0 pp and CI upper bound < 0 | "rationale helps" |
| otherwise | "inconclusive" |

**How each outcome would be read (stated now):**
- **Both sizes "no detectable rationale benefit".** The rationale is not what drives MM-CoT's accuracy at either size. The Table 6 one-stage baseline (82.62 / 84.56) is then likely under-trained or set up differently.
- **Base "no benefit", large "rationale helps".** The rationale pays off only at scale. Our base-size result stays as it is, with no generalisation.
- **Large "inconclusive".** Reported as such. One seed limits large.

## Secondary (reported, no gate)
- Per-seed test accuracy, best epoch, validation curve, and the session log (configuration, seconds, peak memory, GPU).
- Base 20 vs 10 epochs, paired by seed (PLAN_v4 seed 0, PLAN_v6 seeds 1–2), with CI.
- The gap to the paper's Table 6 "w/o Two-Stage Framework" numbers.

## Exclusion and stopping rules
- **Failed training.** A seed whose best validation accuracy is below 75% counts as failed. It is reported and excluded.
- **Missing seeds.** If any seed of a size is missing or excluded, H10 for that size is reported as not analysable, with the partial Δ shown.
- **Runaway large run.** If large has not finished after 5 sessions, it is stopped and reported as not analysable.
- **One analysis.** `p10_analysis.py` is run once, after all four runs exist. Base may be analysed first if large is still running. The base result is then frozen and is not re-run.

## Known limitations (stated in advance)
- One learning rate (5e-5); the paper selected from two.
- One large seed.
- The README's 50-epoch large command is not followed.
- The direct-answer model is compared with the released pipeline, not with a pipeline we retrained. PLAN_v6's RMC covers the matched-retrain comparison at 10 epochs.

## Frozen code (SHA-256 prefixes)
| File | Hash |
|---|---|
| `phase10.py` | `c0983999c4b5369b` |
| `p10_analysis.py` | `8574712e03800b67` |
| `build_phase10.py` | `d64ff9ad0f07f146` |
| `p10_base_s0.ipynb` | `5a90516fd93af71d` |
| `p10_base_s1.ipynb` | `25fde7496b84b2e8` |
| `p10_base_s2.ipynb` | `4383ef53e38ada04` |
| `p10_large_s0.ipynb` | `554086dd62a42ac3` |
| `test_phase10_resume.py` | `203c3ca5c1310a2c` |
| `test_phase10_dryrun.py` | `4d819e89c9719830` |
| `mmcot_mismatch.py` | `19f9fee1fb75b399` |
| `mmcot_sprint.py` | `2cd52a4d527b6868` |
| `battery_analysis.py` | `7607946e703222cc` |

## Deviations (operational, logged during execution)
- **2026-11-23, un-parked by user decision.** This is the matched direct-answer test against Table 6 "w/o Two-Stage" (82.62 base). [redacted: private correspondence] Code, notebooks, analysis and decision rules are unchanged; all 12 frozen hashes were re-verified on 23 Nov. Account: <account-5>, queued after PLAN_v13 Part B.

## Amendment 1 (24 Nov 2026, before any large result): the large run does not fit a T4

**What happened.** The first `p10_large_s0` session (<account-4>, Tesla T4) stopped before training began. All four pre-registered memory settings ran out of CUDA memory, and the run ended with "no configuration fits". Base is unaffected; it fits with the first setting. No accuracy for large exists.

**Cause.** FLAN-Alpaca-large in fp32 with AdamW needs about 12.5 GB for weights, gradients and the two Adam moments. That leaves too little of a T4's ~15 GB, especially with the temporary copies PyTorch's default (foreach) AdamW makes during the step.

**Changes. Same optimisation maths, effective batch 8, fp32, schedule, clipping and data order.**
1. A fifth memory setting, (batch 1, accumulation 8, gradient checkpointing), is tried after the four frozen ones.
2. AdamW uses `foreach=False`. This is the same update, computed tensor by tensor, without the foreach temporaries.
3. The resume checkpoint (~9 GB for large) is deleted just before it is rewritten. Two copies would exceed Kaggle's 20 GB output disk. The state being saved is in memory, and the previous session's copy stays in its own output.
4. The large notebook sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. This is an allocator setting only.

The base notebooks are not rebuilt and keep their frozen hashes. `build_phase10.py` now takes the names of the notebooks to rebuild.

**Checks before launch.**
- `tests/test_phase10_resume.py` passes on CPU with the changed code. Pauses give max weight diff 0, and the result is identical to `mmcot_mismatch.finetune`.
- Then `p10_large_probe.ipynb` (built by `build_p10_probe.py`; it computes no accuracy) measures:
  - whether setting 5 fits;
  - the speed over 20 steps;
  - the size of a full checkpoint save, and whether training resumes from it;
  - the scoring speed;
  - disk use.

**Launch rule (fixed now).** `p10_large_s0` (new hash below) is launched only if all of these hold:
- the probe prints PROBE DONE;
- peak memory is ≤ 14.5 GiB in both the training and the resume steps;
- the projected number of sessions is ≤ 5 (the runaway rule, unchanged). The projection is 20 epochs × 1,591 steps × the measured s/step, plus scoring, divided into 10 h sessions.

If any check fails, large is reported as not runnable on Kaggle T4 under the paper's recipe, and nothing else is changed without a new amendment.

| File | SHA-256 (first 16) |
|---|---|
| `phase10.py` | `41df37ce4b2dd295` |
| `p10_large_probe.ipynb` | `7e4e6219f84300f1` |
| `p10_large_s0.ipynb` | `02b3e1c25ed1ba2a` |

### Amendment 1: probe result and launch decision (24 Nov 2026, before any large result)
`mmcot-p10-large-probe` (<account-4>, Tesla T4) printed PROBE DONE.

| Check | Measured | Rule | Pass? |
|---|---|---|---|
| Setting 5 (1 × 8, grad ckpt), longest inputs | fits; 7.25 s/step; peak 12.1 GiB | — | yes |
| Peak memory, 20 ordinary steps | 12.05 GiB; 4.49 s/step including one checkpoint save | ≤ 14.5 GiB | yes |
| Peak memory, resume step | 12.05 GiB; resume works | ≤ 14.5 GiB | yes |
| Size of a full checkpoint | 9.49 GB; 11.5 GB of disk left | — | yes |
| Scoring speed | 0.153 s per item at batch 16 | — | — |
| Projected sessions | training: 20 × 1,591 × 4.49 s = 39.7 h; scoring: at most 10 validation passes plus 10 test passes, 3.6 h; total 43.3 h, so **5 sessions** of 10 h | ≤ 5 | **yes, at the limit** |

All checks pass, so `p10_large_s0` (`02b3e1c25ed1ba2a`) is launched. The projection leaves 6.7 h of margin in the fifth session. If the run has not finished after 5 sessions, it is stopped and reported as not analysable. This is the frozen runaway rule, unchanged.

### Amendment 1: large session 1 observation (25 Nov 2026)
With `foreach=False`, the fourth frozen setting (2 × 4, gradient checkpointing) fits: peak 12.3 GiB, 5.04 s/step on the longest inputs. The selection rule picked it, so the fifth setting was not needed. Measured pace is about 9,300 s per 2 epochs including validation and test scoring. That gives about 26 h for 20 epochs, i.e. 3 sessions, inside the 5-session limit. Interim test numbers printed in the log are not analysed. `p10_analysis.py` runs once, after all four runs finish.

### Record correction (14 Dec 2026, no change to any run or result)
Amendment 1 (commit 5240cd3) changed `build_phase10.py` in the same commit but its table did not list the new hash. The builder at 5240cd3 is byte-identical to the current file:

| File | SHA-256 (first 16) |
|---|---|
| `build_phase10.py` | `e8211b718295932d` |
