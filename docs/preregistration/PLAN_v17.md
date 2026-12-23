# PLAN_v17: M3CoT replication of the MM-CoT reader results (frozen 2026-12-09, before any run)

## Why
On ScienceQA, one stage-1 model gave the chain F-35 → F-38 → F-39 → F-40:
- answer-stage training on natural, out-of-fold rationale errors recovers natural errors (+30.0);
- the recovery comes from exposure to wrong *stated answers*, not format or question set (E = +27.8, Q ≈ 0);
- departures land on the question-only answer;
- a question-only override rule beats the trained reader (+3.0 on F).

None of it has been tested on a second benchmark. PLAN_v14 used zero-shot Qwen2-VL-2B, which cannot test claims about training. PLAN_v17 rebuilds the same two-stage pipeline (FLAN-Alpaca-base + fusion, same recipes) on M3CoT.

## Data (fixed now; checked on CPU before freezing)
- M3CoT (`LightChen2333/M3CoT`, HF parquet). The filter is PLAN_v14's (image, 2–5 options, answer in range). Splits after filtering:
  - train 7,859 (4 dropped);
  - val 1,108;
  - test 2,318 (the HF release; the paper states 2,358).
  - 11,285 unique images.
- Records use ScienceQA's fields (`phase17.record`): lecture "", caption "" (M3CoT has none), solution = human rationale, hint = context.
- Vision: ViT-L/32-384 `forward_features` (145 × 1024), as the official `extract_features.py`, with the original weights (`timm/vit_large_patch32_384.orig_in21k_ft_in1k`). One row per image_id.
- **Stated answer** (`phase17.stated`): the last line naming option letters, if it names exactly one; PLAN_v14's `split_gold` rule. Generated text loses the backslash of "\\n"; `phase17.lines` restores line breaks. Checks on gold train rationales:

  | Rationale form | Parse rate | Parsed letter = gold |
  |---|---|---|
  | as stored | 91.8% | 99.2% |
  | flattened the way the tokenizer does | 88.5% | 99.1% |

- **Rfix edit** (`phase17.fix_letter`): the stated letter in the commitment line is replaced by the gold letter and re-verified. A 500-item round trip on gold was 500/500. If the edit fails, commitment lines are removed until none states a wrong letter.
- Rationale length: median 129 words, 99th percentile 382, within the 512-token output cap.

## Pipeline (frozen modules unchanged; new code only in `phase17.py`)
1. **Stage 1, full** (`p17s1_full`): train on all of train with the phase13.s1 recipe (lr 8e-5, effective batch 8, 20 epochs, output 512). Generate val + test rationales; these are the test-time rationales.
2. **Stage 1, cross-fit** (`p17s1_f0`, `p17s1_f1`): `phase13.s1` unchanged. Two halves stratified by domain; out-of-fold rationales for all of train.
3. **Direct answer** (`p17_iap_s0`, `p17_iap_s1`): `phase10.run("base")` unchanged (20 epochs, best val epoch). This is the question-only reference.
4. **Stage 2** (amendment, after the gate): `phase13.s2` unchanged, with the ScienceQA-only extra conditions off. Arms × seeds 0, 1:
   - **keep:** gold human rationales;
   - **Rnat:** out-of-fold rationales;
   - **Rfix:** out-of-fold rationales with wrong stated letters corrected.

   Epochs are selected on val with the full stage-1 val rationales. Each run is scored on test with real and blank image features.

## Hypotheses (tested on M3CoT test)
- **NAT** = test questions whose full stage-1 rationale states exactly one option, and it is wrong. **F** = states exactly one option. **FC** = F minus NAT.
- **H17d (primary; F-39 replication):** E = Rnat − Rfix, accuracy on NAT.
  - **"exposure drives recovery":** lower bound > 0 and E ≥ 5 pt.
  - **"small effect only":** lower bound > 0, E < 5.
  - **"no exposure effect":** otherwise.
  - The bar is 5, not 10, because recovery is capped by question-only accuracy on NAT, which was low on M3CoT in PLAN_v14 (7.8% for the zero-shot model).
- **H17b (F-35 replication):** Rnat − keep on NAT; "recovers" if the lower bound > 0.
- **H17c (F-37 replication):** fallback residual for Rnat with the IAP17 reference. Same labels as PLAN_v15 Part C.
- **H17r (F-40 replication):** the PLAN_v16 rule with single-seed IAP17 and τ chosen on val. rule − Rnat on F; "rule beats trained reader" if the lower bound > 0.
- **Statistics:** per-question means over seeds; 95% bootstrap clustered by `skill` (= topic); cluster permutation p.

## Stage-1 gate (checked before the stage-2 amendment; no test labels used)
- **G1:** parse rate of the full stage-1 **val** rationales ≥ 60%.
- **G2:** the wrong share among stated out-of-fold training rationales is between 10% and 70%.
  - This replaces PLAN_v13's "> 40% = stage 1 failed" rule. The M3CoT paper reports fine-tuned MM-CoT base at 44.85% (Table 2; read from a page summary, so a sanity range only), so a wrong share near 50% is the expected regime, not a failure.
- **G3:** among stated val rationales, the share naming the gold option ≥ 35%.
- **If a gate fails:** stop and report. No stage-2 runs, no re-tuning of stage 1.

## Amendment before stage 2 (rules fixed now)
- **Contents:** the arm inputs and their hashes; the stage-2 notebooks; the analysis script; numeric predictions.
- **Sources for predictions:** validation only (full stage-1 val rationales and IAP17 val predictions) and the gate statistics. No test outputs are opened before the analysis.

## Phase 0 smoke (`p17_smoke`, before the real runs)
- Setup: features shape and image count.
- Stage 1: 1 epoch on 400 questions; 96 val/test rationales generated; parse rate reported, no threshold.
- Stage 2: keep for 2 epochs on 200 questions, to check the s2 path and output names.
- Timing: measured per-epoch and generation times.
- **Runtime rule:** if extrapolated full stage-1 time exceeds 11 h, it runs in two sessions using the built-in resume. No recipe change.

## Execution
- Accounts <account-2>, <account-3>, <account-4> (this line's accounts); at most 2 runs per account at once.
- Session-safe: outputs of a previous session attached as input are restored first.

## Limits (stated in advance)
- **Same architecture family** (FLAN-Alpaca-base MM-CoT) on a second benchmark. A different stage-1 model family is not tested.
- Vision features use modern timm with the original ViT weights, not the authors' feature files (none exist for M3CoT).
- No captions.
- 2 seeds per stage-2 arm and per IAP.

## Frozen hashes (stage 1, IAP, smoke)
| File | Hash |
|---|---|
| `phase17.py` | `0c289e6ca66b4a02` |
| `build_phase17.py` | `c15f73a8227cf95a` |
| `p17_smoke.ipynb` | `43b36d3550bb7978` |
| `p17s1_full.ipynb` | `5b4076cc8196438b` |
| `p17s1_f0.ipynb` | `b8b1eba069a86601` |
| `p17s1_f1.ipynb` | `7cfd01d5775c3ed6` |
| `p17_iap_s0.ipynb` | `2615320ff989ac33` |
| `p17_iap_s1.ipynb` | `81373e36ece8bb05` |

**Amendment 1 (2026-12-09, after the Phase 0 smoke, before any real run):**
- **Smoke result** (`results_p17_smoke/`, <account-4>, Tesla T4):
  - Setup: 574 s; features 11,285 × 145 × 1024.
  - Stage 1: 1 epoch on 400 questions took 51 s; 96 rationales generated.
  - Stage 2: keep, 2 epochs on 200 questions, scored and renamed correctly (val 29.2).
  - The rationales are degenerate after 1 epoch, so their parse rate of 0% is not informative.
- **Parser change.** The smoke outputs carry **no line breaks at all** ("… odor. 2. The …"). The line-based rule would then see one line naming several letters. `phase17.stated` now looks for the commitment per **sentence**: lines split into sentences (`phase17.units`). The Rfix fallback removes sentences, not lines.
  - Gold train checks, line rule vs sentence rule:

    | Rationale form | Line rule | Sentence rule |
    |---|---|---|
    | as stored | 91.8% / 99.2% | 91.8% / 99.1% |
    | glued "n" | 88.5% / 99.1% | 88.6% / 99.1% |
    | line breaks → spaces | 69.5% / 99.8% | **88.4% / 99.2%** |

    (parse rate / parsed = gold)
  - Rfix on simulated out-of-fold text (40% stated letters corrupted), both forms: round trip 2,946/2,946 and 2,926/2,926; 0% wrong after editing.
  - Forced removal path: 875/875 removed, 0 wrong stated left.
- **Runtime extrapolation** (T4):
  - full stage 1 about 5.5 h training + 40 min generation;
  - each fold about 3.6 h.
  - All are under 11 h, so one session each.
- **New hashes:**

| File | Hash |
|---|---|
| `phase17.py` | `df27a8350f3211d0` |
| `build_phase17.py` | `c15f73a8227cf95a` |
| `p17_smoke.ipynb` | `f92c6c522c3e491d` |
| `p17s1_full.ipynb` | `badd7c76311b5dc1` |
| `p17s1_f0.ipynb` | `7f8de0730f65683d` |
| `p17s1_f1.ipynb` | `ccbdba4328d1a94d` |
| `p17_iap_s0.ipynb` | `2ea7a08ad148d6ea` |
| `p17_iap_s1.ipynb` | `9380005608f6e926` |

**Execution note (2026-12-09 11:45):** `mmcot-p17s1-f1` v1 (<account-4>) failed during setup on a Hugging Face CDN read timeout (`ReadTimeout … us.gcp.cdn.hf.co`), before any training. The same frozen notebook was re-pushed unchanged as v2. The other four runs were unaffected.

**Execution note (2026-12-09 12:01):** `mmcot-p17s1-f0` v1 (<account-3>) was cancelled by Kaggle while queued (CANCEL_ACKNOWLEDGED, never started). The same frozen notebook was re-pushed unchanged; Kaggle reported it as "version 8" (earlier version numbers on this slug are not visible from the CLI).

**Execution note (2026-12-09 13:55):** `mmcot-p17s1-f1` v2 (<account-4>) failed again during setup on the same Hugging Face CDN read timeout, while downloading the ViT weights, before any training. `mmcot-p17-iap-s0` (<account-2>) completed at the same time, freeing a slot there. The same frozen notebook (hash unchanged) was re-pushed unchanged on <account-2>, which is permitted by the account list above. No code or input changed. If this timeout happens a third time, setup will be amended to retry downloads before any further push.

**Execution note (2026-12-09 14:00):** `mmcot-p17-iap-s0` outputs were downloaded to `results_p17_iap_s0/`; the run's `phase17.py` hash matches the frozen one (df27a8350f3211d0). The file `p17iap_s0_done.json` is written by the frozen training code and reports test accuracy together with validation accuracy (val 47.1, test 45.9), so one test-set number of the question-only fallback model was seen at download. No item-level test output was opened. Amendment 2 predictions will still be set from validation and out-of-fold data only.

**Stage-1 gate (2026-12-09 19:20):** all five runs completed; each run's `phase17.py` hash is df27a8350f3211d0 and each executed notebook's code cells match the frozen notebook. Outputs (no weights) are in `results_p17s1_full/`, `results_p17s1_f0/`, `results_p17s1_f1/`, `results_p17_iap_s{0,1}/`. Gate computed by `p17_gate.py` from val and out-of-fold train rationales only (`results/p17_gate.json`):

| Gate | Value | Rule | Result |
|---|---|---|---|
| G1 val parse rate | 78.1% (865/1108) | ≥ 60% | pass |
| G2 out-of-fold wrong share (stated) | 56.7% (of 5,952 stated; OOF parse 75.7%) | 10–70% | pass |
| G3 val stated-right | 43.5% | ≥ 35% | pass |

All gates pass; amendment 2 follows before any stage-2 run.

## Amendment 2 (2026-12-09, after the gate, before any stage-2 run)
No stage-2 run exists. Everything below was decided from out-of-fold **training** rationales and **validation** data only. No test output of any stage-2 model exists, and no item-level test output was opened.

### Deviations from the frozen design
1. **Rfix edit changed** (`phase17.fix_option` replaces `fix_letter` in `arm_rationales`).
   - **Why:** an audit of the frozen edit on the out-of-fold training rationales found that, in 1,348 of 3,377 wrong commitments (40%), the commitment sentence still quoted the wrong option's text after the letter swap, e.g. `choice "(E) 1.9, 2.5"` where 1.9, 2.5 is the wrong option. Rfix would then still expose the reader to a wrong stated answer, and E = Rnat − Rfix would be biased toward zero by construction.
   - **New edit:** commitment sentence only, as the ScienceQA Part D Rfix (`phase12._swap_option`). `(X) <wrong text>` becomes `(G) <gold text>`; otherwise the letter is swapped and the quoted option text swapped for the gold text. The result must parse to gold and quote no non-gold option's text (or that text's first sentence). If not, the sentence becomes `So, the answer is (G) <gold text>.` If that also fails, commitment sentences are removed as before.
   - **Counts** (train, 3,377 wrong stated): 1,063 adjacent swap, 2,147 letter + text swap, 97 sentence rule, 70 removed. After editing, 0 wrong stated letters and 0 commitment sentences quoting a non-gold option's text.
   - **Audits:** audit 1 (50 random edits) found 2 problems: a different wrong option's text was quoted, and a quoted option was cut by the sentence splitter. These led to the non-gold-text check. Audit 2 (50 new random edits) was clean.
2. **Download retry.** Setup now retries Hugging Face downloads (`phase17._hf`: 6 tries, 30 s × try back-off). This follows the two f1 setup failures. It changes no computation.
3. **H17r wording "single-seed IAP17"** is read as in PLAN_v16: the rule is applied per IAP17 seed (0, 1), each with its own τ, and accuracies are averaged over the two seeds.

### Inputs (dataset `<account>/mmcot-p17-inputs`, private, on each account)
| File | sha256[:16] |
|---|---|
| `p17s1_full_rationales.json` | `15ebfc88f279a95c` |
| `p17s1_f0_rationales.json` | `dc8bab6e9ea3f589` |
| `p17s1_f1_rationales.json` | `13a9367f5e28f85e` |

The arm training rationales are built inside each job by `phase17.arm_rationales` (deterministic). The counts above come from the same function run locally.

### Frozen files
| File | sha256[:16] |
|---|---|
| `phase17.py` | `3017c2a8504d9e12` |
| `build_phase17_s2.py` | `0a77aeb59c4f431d` |
| `p17_analysis.py` | `b16ff96e16c7eb66` |
| `p17_gate.py` | `bfcf6ece9e209537` |
| `p17_keep_s0.ipynb` | `df76bc5b94fccfb7` |
| `p17_keep_s1.ipynb` | `93b9634a4abf1b51` |
| `p17_Rnat_s0.ipynb` | `952850131567461e` |
| `p17_Rnat_s1.ipynb` | `9da5686acdb2e614` |
| `p17_Rfix_s0.ipynb` | `2c37c72dab3ba865` |
| `p17_Rfix_s1.ipynb` | `7a69edad3b257341` |

The stage-1, IAP and smoke notebooks are unchanged; they were restored from git after the builder rewrote them, and they keep their amendment-1 hashes.

### Accounts
- <account-2>: `p17_Rnat_s0`, `p17_Rfix_s0`.
- <account-3>: `p17_Rnat_s1`, `p17_Rfix_s1`.
- <account-4>: `p17_keep_s0`, `p17_keep_s1`.

Each arm's two seeds are on different accounts, except keep, which is secondary.

### Analysis
- `p17_analysis.py` is run once on test after all six runs are verified.
- Dry run on val with stand-in arms passed (val F 865, NAT 489, FC 376); it prints counts and τ only.
- The stage-2 kernel logs print a test accuracy line. Logs are used only to verify the runs; the test accuracy lines are not read before the analysis.

### Validation facts used for predictions
- Full stage-1 val: F 865 of 1,108; stated answer right 43.5% of F (NAT 489, FC 376).
- IAP17 (mean of seeds 0, 1) on val: NAT 32.0%, FC 66.9%, F 47.2%, ALL 46.5%. IAP17 NAT accuracy caps how much recovery a fallback reader can show.
- Rule τ on val-F: **0.0 for both seeds**; question-only answers beat the stated answers on val-F (47.2 vs 43.5).
  - With τ = 0 the rule answers IAP17's top option whenever it differs from K, so on test the rule equals IAP17 on F.
  - H17r therefore tests IAP17 against Rnat on F, and rule − IAP17 is 0 by construction (reported, not interpreted).

### Predictions (committed before any stage-2 run)
- **H17d (primary): "exposure drives recovery".**
  - Rfix NAT ≤ 5%: a reader never shown a wrong stated answer follows it, as on ScienceQA (Rfix 2.0).
  - Rnat NAT between 10% and 32%: departures fall back on question-only knowledge, capped near IAP17's val NAT 32.0%.
  - E ≥ 5 with lower bound > 0.
  - **Kill:** "no exposure effect". Exposure would then not replicate beyond ScienceQA.
- **H17b: "recovers"** (Rnat − keep on NAT, lower bound > 0); keep NAT ≤ 5%.
- **H17c: Rnat "fallback explains".** This is the F-37 label. On ScienceQA, the Part B secondary found Rnat exceeding fallback (+4.9), so "exceeds fallback" would repeat that secondary rather than F-37.
- **H17r: "no detectable difference"** (rule = IAP17 on F, expected 45–50%; Rnat F expected 42–52%). The ScienceQA "rule beats trained reader" result is not predicted to replicate, because here the stated answers are worse than question-only answers on val.

**Execution note (2026-12-09 20:10):** stage-2 pushes.
- `p17_Rnat_s1`, `p17_Rfix_s1` (<account-3>) and `p17_keep_s0`, `p17_keep_s1` (<account-4>) were pushed; hashes and job cells were checked by the launcher.
- `p17_Rnat_s0` and `p17_Rfix_s0` were refused on <account-2>: its weekly GPU quota is used up.
- **Account change:** `p17_Rnat_s0` moves to <account-4> and `p17_Rfix_s0` to <account-3>. Both have the same input dataset, and the notebooks are unchanged. Each is pushed when a slot frees on its account (2-session limit).
- With this change both Rfix seeds run on <account-3>; account does not enter the analysis.

**Execution note (2026-12-09 20:15):** the problems file used by `p17_gate.py` and `p17_analysis.py` (`{"P", "S"}` from `phase17.load`, 7,859 / 1,108 / 2,318) is kept at `data_m3cot/m3cot_P.json` (gitignored, public data; sha256[:16] `ad41869fca67e7ca`).

**Execution note (2026-12-10 02:45):** first four stage-2 runs verified.
- `p17_Rnat_s1`, `p17_Rfix_s1`, `p17_keep_s0` and `p17_keep_s1` completed.
- Each run's `phase17.py` hash is 3017c2a8504d9e12, and its executed code cells match the amendment-2 notebook.
- **Arm stats built inside the jobs:**
  - Rfix_s1 = 3377 wrong stated / 3307 fixed (1063 adjacent, 2147 letter + text, 97 sentence rule) / 70 removed, identical to the local audit;
  - Rnat_s1 all zero;
  - keep empty.
- keep_s0's setup hit one HF download failure and recovered on the first retry.
- Logs were scanned for error lines only; test-accuracy lines were not read.
- Outputs are in `results_p17_{arm}_s{seed}/`.
- `p17_Rnat_s0` (<account-4>) and `p17_Rfix_s0` (<account-3>) were pushed at 02:36 when slots freed.

**Execution note (2026-12-10 11:50):** `p17_Rnat_s0` and `p17_Rfix_s0` completed and were verified the same way.
- `phase17.py` hash 3017c2a8504d9e12; code cells match.
- Rfix_s0 arm stats are identical to the audit; Rnat_s0 is all zero.
- No error lines in either log.
- All six stage-2 runs are verified; `p17_analysis.py` is run once next.

**Execution note (2026-12-10 11:55):** the first call to `p17_analysis.py` stopped before computing anything. Its file search `results*/**/p17_keep_s0_test.json` also matched the smoke run's 200-question output (`results_p17_smoke/out/p17_keep_s0_test.json`), and the script refuses ambiguous matches. No number was computed or printed. The smoke folder was renamed to `smoke_p17_outputs/` (contents unchanged), so the search no longer reaches it. The analysis script is unchanged (hash b16ff96e16c7eb66), and the run that follows is its one test run.
