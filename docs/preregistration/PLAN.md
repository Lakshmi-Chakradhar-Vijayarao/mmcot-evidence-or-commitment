# One-day plan — Train–Test Context Mismatch in Multimodal-CoT

**Paper:** Zhang et al., *Multimodal Chain-of-Thought Reasoning in Language Models*, TMLR 2024 — https://arxiv.org/abs/2302.00923
**Code:** https://github.com/amazon-science/mm-cot · **Checkpoints:** https://huggingface.co/cooelf/mm-cot
**Files here:** `mmcot_mismatch.ipynb` (run on Kaggle) · `mmcot_mismatch.py` (logic, embedded in the notebook) · `REPORT_TEMPLATE.md` · `build_notebook.py` (regenerates the notebook)

---

## Pre-registration (written 2026-11-14, before any GPU result was seen)

**Problem (verified in the official code):** the answer stage is trained on `Solution: {gold lecture} {gold solution}`
(`utils_prompt.py:67`, used when no `test_le` file is given — the training split in `main.py`) but tested on stage-1 output,
which was trained to emit only `Solution: {solution}` (`utils_prompt.py:125`) and is passed via `--test_le`.

**Primary hypotheses** (one family, Holm-corrected, α = 0.05, paired exact McNemar + 95% paired bootstrap CI):

| ID | Hypothesis | Comparison |
|---|---|---|
| H1 | The missing lecture costs accuracy | `A_goldlec_gensol` > `BASE` |
| H2a | Restoring a retrieved training lecture recovers accuracy | `B_retrieved` > `BASE` |
| H2b | Relevance matters, not extra text | `B_retrieved` > `B_othersubj` |
| H2c | Meaning matters, not vocabulary/length | `B_retrieved` > `B_shuffled` |
| H5 | Training the answer stage on generated rationales beats the same training on gold format | `C2_generated` > `C0_trainformat` (both evaluated with `BASE` text) |

**Secondary (not corrected, reported as exploratory):**
- H3 negative control: on questions whose gold lecture is empty (16.7%), `B_retrieved` − `BASE` ≈ 0.
- H4: the H2a effect is larger where the generated rationale does **not** contain the correct answer text.
- Robustness: H2a excluding the 8.8% of test questions whose text is duplicated in train.
- Image use: `IMG_blank` / `IMG_swap` lower accuracy on image questions; `IMG_blank` leaves no-image questions unchanged.

**Addendum (2026-11-14, before any GPU result):** a CPU check with the released model showed ~15% of `B_retrieved`
inputs exceed T5's 512-token limit, so their tail (generated solution end + `Answer:` cue) is cut off. Added secondary
condition `B_retrieved_fit` (lecture trimmed so the input fits). `B_retrieved` stays the primary, training-faithful condition.
Also: the released base checkpoint's own `test_results.json` reports **85.95%** (paper: 85.31%) — Part 0 targets 85.95.
Environment: Kaggle now runs Python 3.13; we use transformers 4.30.2 with a modern `tokenizers` (version check relaxed),
verified to give outputs identical to the authors' released predictions on a CPU sample.

**Decision rule:** a hypothesis is "supported" only if its Holm-adjusted p < 0.05 **and** the CI excludes 0. A null result is reported as a result.

**Data facts measured before running (ScienceQA, official splits):** 256 distinct training lectures for 12,726 questions;
99.9% of non-empty test lectures appear verbatim in train; TF-IDF 1-NN retrieves the exact gold lecture for 84.3%;
16.7% of test questions have no lecture; the gold solution contains the correct answer text for 71.1%.

---

## Schedule

| Time | Step | Output | If it goes wrong |
|---|---|---|---|
| 0:00–0:30 | Kaggle: new notebook → *File → Import* `mmcot_mismatch.ipynb`; Settings: GPU T4 ×1, Internet on. Run setup cells (install + 8.5 GB download) | env + data | Install fails → the cell auto-builds `tokenizers` with Rust; if `transformers` version assert fires, restart kernel and re-run |
| 0:30–0:45 | **Part 0** reproduce | ours vs released vs 85.31, exact agreement % | Agreement < 99% → set `PAD_TO_MAX=True`, delete `out/preds_BASE.json`, re-run |
| 0:45–1:30 | **Parts A, B, Img** (10 inference runs) — *write report §1–2 while it runs* | `out/preds_*.json` | CUDA OOM → `BS=16` |
| 1:30–2:30 | **Part C-lite**, seed 0 (3 fine-tunes on val) — *write §3–4 while it runs* | `out/preds_C*` | Out of time → set `RUN_PART_C=False`; report it as future work |
| 2:30–3:15 | Optional: `C_SEEDS=[0,1,2]` for variance | 6 more runs | Skip if behind schedule |
| 3:15–3:30 | Analysis cells | `results.csv`, `primary_tests.json`, `stratified.csv`, `conditions.png` | — |
| 3:30–7:30 | Write `REPORT_TEMPLATE.md` → report; fill tables from the CSVs | final report | — |
| 7:30–8:00 | Download `/kaggle/working/out` (zip), proof-read, check every number against the CSVs | submission | — |

**Before running any GPU cell, save this file with its date.** That's your evidence the hypotheses were fixed in advance.

## What not to claim
- Not "reproduced Multimodal-CoT": say **evaluation reproduction with released weights** (+ continued training in Part C-lite).
- Not "retrieval-augmented generation": prior work (Liu et al. 2023, arXiv:2312.01714) retrieves *demonstrations for prompting*; ours restores *training-time context* in a fine-tuned model.
- Gold-lecture / gold-solution cells are **oracle analyses**, never a method (they use test annotations).
- Part C-lite continues training a released checkpoint on the val split — it is not a full retrain, and val is no longer available for model selection.
