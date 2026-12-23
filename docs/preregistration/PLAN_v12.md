# PLAN v12: does the training-format effect generalise, and is it about content or wording?

**Frozen 2026-11-21, before any run. Committed to git before execution.**

**Launch gate.** Nothing here runs unless PLAN_v11 H11a comes back "replicates". If it comes back "partial", the user decides. If it comes back "does not replicate", PLAN_v12 is cancelled.

## Questions
1. **Generality.** Does removing stated answers from the training rationales reduce answer-statement following in a different reader architecture?
2. **Wording familiarity (the main confound).** The Z4 reader rarely saw "Therefore, the answer is X" in training. Is its lower following rate only because that wording is unfamiliar?
3. **Content vs format.** Keep the sentence but make its content unreliable. Does that also reduce following?
4. **Human evidence.** Does the effect hold when the evidence is the human-written gold solution, which is correct by construction, rather than model-judged?

## Readers
| Reader | Model | Inputs | Recipe | Seeds |
|---|---|---|---|---|
| mm | FLAN-Alpaca-base + fusion (the Z4 reader) | text + ViT features | PLAN_v9: 10 epochs, lr 5e-5, batch 8, best of even epochs on validation | 0, 1 |
| dec | Qwen2.5-0.5B (base), decoder-only, full fine-tuning | text only (the same source text, including captions) | 3 epochs, AdamW lr 1e-5, wd 0.01, 3% warm-up then linear decay, effective batch 16, fp16 autocast, max 1024 tokens (prompt truncated from the left), best epoch on validation | 0, 1, 2 |

Both readers train on the official stage-2 format, `Solution: {gold lecture} {gold solution}`. Both are tested with the released MM-CoT base stage-1 rationales. Readout: mm uses option scoring; dec uses the softmax over option letters after " The answer is (".

## Training arms (`phase12.training_texts`)
- **keep:** gold solutions unchanged. This is Z4 rate 0, verified identical to `phase9.training_pairs(rate=0)`.
- **remove:** the stated-answer sentence deleted from all 5,702 eligible solutions. This is Z4 rate 1.0, verified identical to `phase9.training_pairs(rate=1.0)`.
- **corrupt:** the stated-answer sentence kept, but on a random 50% of eligible solutions the option it names is swapped for another option inside the same sentence. 2,744 were corrupted and 99 swaps failed and were left unchanged. The answer target stays gold. Related method: SCOTT's counterfactual rationales; here it is a mechanism control.

## Test conditions
- All PLAN_v6 profile and PLAN_v5 battery conditions.
- **N_NOVEL:** evidence + "The option most consistent with this is {X}." No arm saw this wording in training.
- **G_\*:** on the 1,940 test questions whose gold solution states the gold option:
  - G_ORIG: the gold solution;
  - G_E_ONLY: the gold solution with its stated answer removed;
  - G_WRONG: G_E_ONLY + "Therefore, the answer is {Xg}.";
  - G_NOVEL: G_E_ONLY + the new wording with Xg.
  Xg is a random option other than gold, seed 0.

## Hypotheses (per reader; arm minus keep; per-question values averaged over seeds; skill-clustered CI; cluster permutation p)
Label rule: **"effect"** if Δ ≤ −10 pp, CI upper < 0 and p < 0.05; **"no effect"** if |Δ| < 5 pp and p ≥ 0.05; otherwise **"partial"**.

| ID | Arm | Measure | Reading if "effect" | Reading if "no effect" |
|---|---|---|---|---|
| H12a (dec) | remove | S_C (E + wrong statement, released rationales) | Z4 transfers to a decoder reader | Z4 is specific to the MM-CoT reader |
| H12b (both) | remove | S_NOVEL (a second wording no arm saw) | the drop generalises across conclusion wordings | the remove reader resists only the one template |
| H12c (both) | corrupt | S_C | the reliability of the stated answer in training sets the reliance on it (with format held familiar) | familiar format alone keeps the reliance |
| H12d (both) | remove | G_FOLLOW (human gold evidence + wrong statement) | the effect holds with correct, human-written evidence | the effect depends on generated evidence |

**Note on familiarity (added before any run).**
- "the answer is" occurs in only 3 of the 12,726 gold training solutions. So the S_C template is already new wording for every arm, including keep, which still follows it 92.8%.
- What differs between keep and remove is exposure to option-asserting conclusions as a category, whatever the wording. N_NOVEL therefore cannot separate category familiarity from reliability.
- **H12c (corrupt) is the test that holds the category familiar.** If corrupt reduces following, reliability matters. If only remove does, category familiarity is not ruled out.

**Secondary:**
- corrupt on S_NOVEL and G_FOLLOW;
- test-accuracy Δ with CI ("no accuracy cost" means the CI lies within ±1.5 pp);
- U_E (evidence only minus original on F) and U_G (gold evidence only minus gold original);
- wrong statement placed first, negation, wrong statement with empty evidence.

The H12a/b/d labels for mm restate Z4 on 2 seeds. For mm, H12a is a consistency check, not new evidence.

## Exclusion and stopping
- **Failed training:** best validation accuracy below 75% (mm) or 70% (dec). A reader-arm with a failed or missing seed is not analysable.
- **One analysis:** `p12_analysis.py` runs once, after all 15 runs exist. One reader may be analysed first if the other is delayed, and its result is then frozen.

## Known limitations (stated in advance)
- **One task** (ScienceQA). A second task (e.g. GSM8K) is deferred until this cell is read.
- **Decoder reader fine-tuning:** one learning rate and 3 epochs, untuned. Its accuracy level is reported, not claimed to be optimal.
- **The corrupt arm changes training data content.** Its accuracy may differ for that reason.
- **The G_\* set** uses only gold solutions whose stated answer the splitter finds (1,940 of 4,241 questions).

## Tests run before freezing (CPU)
- `test_phase12_dec.py`: letter tokens match the training target; padding invariance (max diff below 1e-4); loss decreases; end-to-end run.
- `test_phase12_mm.py`: end-to-end run for all three arms.
- `p12_analysis.py` on stand-in data recovers Z4's −25.95 pp.

## Frozen code (SHA-256 prefixes)
| File | Hash |
|---|---|
| `phase12.py` | `b359096371bc10d8` |
| `phase12_mm.py` | `8e9ee5fd31615776` |
| `phase12_dec.py` | `5bb28a6d946d47ce` |
| `build_phase12.py` | `6eb735deac7421ec` |
| `p12_analysis.py` | `1db3b22b74e74d34` |
| `test_phase12_dec.py` | `0ef02c79977cfc57` |
| `test_phase12_mm.py` | `b86599cfbe650497` |
| `p12mm_keep_s0.ipynb` | `37f70a57a906a9d5` |
| `p12mm_keep_s1.ipynb` | `2a759e9542a4eb87` |
| `p12mm_remove_s0.ipynb` | `352d629ee7ab1957` |
| `p12mm_remove_s1.ipynb` | `b83de433ebb97a59` |
| `p12mm_corrupt_s0.ipynb` | `806ed509fde71b39` |
| `p12mm_corrupt_s1.ipynb` | `8ea4607f549db818` |
| `p12dec_keep_s0.ipynb` | `bba7869911ef9fb0` |
| `p12dec_keep_s1.ipynb` | `4c4ce5c830ef1aa8` |
| `p12dec_keep_s2.ipynb` | `c0cdb84836afce7b` |
| `p12dec_remove_s0.ipynb` | `570162932f922c90` |
| `p12dec_remove_s1.ipynb` | `4b2976575322d19f` |
| `p12dec_remove_s2.ipynb` | `f188f1fc081e0894` |
| `p12dec_corrupt_s0.ipynb` | `5e4b2f8ed70e9c37` |
| `p12dec_corrupt_s1.ipynb` | `55453e5f4b382db0` |
| `p12dec_corrupt_s2.ipynb` | `71141229d371d371` |

## Amendments before any run (2026-11-21)
1. **Decoder max length 640 → 1024 tokens.** At 640, 2.5% of training inputs lose their beginning, which includes the options. At 1024 it is 0.04%. Test inputs are at most 650 tokens.
2. **The H12b interpretation is rewritten** (see the note above). The decision rule is unchanged.
3. **Decoder pilot.** When the gate opens, `p12dec_keep_s0` runs alone first, alongside the mm runs. The other 8 decoder runs are queued only after it finishes cleanly, so its runtime and validation accuracy are known. The pilot's output counts as seed 0, because the notebook is unchanged.

4. **Decoder memory fix.** An engineering smoke kernel (real Qwen2.5-0.5B weights, the 640 longest training inputs, not an analysable run) ran out of memory on a 14.6 GB T4. The HF loss computes logits over the 152k vocabulary at every position. The loss now computes logits only for the last K+1 positions (`tail_loss`), and scoring uses `logits_to_keep=1`. CPU tests show both equal the original computation: loss identical to 6 decimals, including unequal target lengths; probabilities within 6e-8. The model, recipe, data and readout are unchanged. The smoke kernel is re-run before any analysable run.

## Deviations (operational, logged during execution)
- **2026-11-21, engineering smoke v2** (not an analysable run): Tesla T4, transformers 5.20.2, torch 2.11. On the 640 longest training inputs: 3.58 s/step, peak memory 9.3 GiB of 14.6 GiB, 13 ms per scored item. Upper-bound estimate for a full decoder run: 2.6 h. The memory fix works.
- **2026-11-21, launch gate lifted by the user** ("run all the relevant runs completely, use all the Kaggle accounts"). PLAN_v12 is launched before H11a is known. The analyses stay frozen. H11a is still analysed first, and the reading in "Launch gate" is unchanged: if H11a does not replicate, PLAN_v12's generality results are reported but the question they answer is moot. Accounts: <account-1> and <account-2>. The decoder pilot rule is kept: the other 8 decoder runs start only after p12dec_keep_s0 completes with validation ≥ 70%.
- **2026-11-21/22, execution logistics (no effect on code, data or analysis):** a third account, <account-5>, was added by the user on 22 Nov and ran p12dec_corrupt_s1, keep_s2, remove_s2 and corrupt_s2. p12mm_keep_s0's first download was empty because the queue fetched it as soon as Kaggle reported it complete; it was re-downloaded by hand and verified, and the queue was patched to re-try incomplete downloads. Overnight sleep of the local machine delayed four downloads; the kernels themselves were unaffected. A GPU-quota guard (`kaggle quota`) held pushes that could not finish within remaining quota. Every run's notebook hash was checked against the table above at push time. All 15 outputs were verified complete (20 condition files + train log each) before `p12_analysis.py` (hash 1db3b22b74e74d34) was run once on 2026-11-22.
