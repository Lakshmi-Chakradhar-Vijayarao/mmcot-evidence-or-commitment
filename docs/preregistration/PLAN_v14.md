# PLAN v14: does wrong-stated-answer following hold on frontier multimodal benchmarks? (M³CoT, MathVista)

**Frozen 2026-11-23, before any run. Committed to git before execution.** This is the third step after cross-fitting: M³CoT and MathVista, because ScienceQA is no longer a frontier benchmark. [redacted: private correspondence]

## Question
On benchmarks with heavier visual reasoning, does a modern end-to-end VLM, reading its own rationale, still follow a wrong stated answer? Does it do so when the evidence is human-written? And does its rationale help or hurt accuracy compared with answering directly?

**Why existing data cannot answer it.** PLAN_v8 measured this model on ScienceQA only: S_C 74.2 [69.1, 78.9], with no detectable image use. No run exists on any other benchmark.

## System (PLAN_v8, unchanged)
- `vlm_arm`: Qwen2-VL-2B-Instruct, fp16, T4.
- The model writes its own greedy rationale (≤ 256 tokens), ending "Therefore, the answer is (X)."
- Prefill scoring: softmax over the option letters after "Final answer: (".
- Images at min/max pixels 256·28² / 512·28².

## Benchmarks (`phase14.py`)
- **M³CoT test** (LightChen2333/M3CoT): all 2,318 questions; every one has an image and ≤ 5 options.
  - Human rationale split (`split_gold`): the last line naming exactly one option.
  - G set: lines whose named option is gold. That is 2,081 questions; 18 name a non-gold option and 219 have no parseable line.
- **MathVista testmini** (AI4Math/MathVista): the 527 multi_choice questions with ≤ 5 options, minus 24 whose choices contain LaTeX backslashes. Those 24 break the frozen `rationale_interventions` option substitution, which uses `re.sub` with the option text as the replacement. That leaves 503.
- **Clusters for CIs:**
  - M³CoT: topic (9);
  - MathVista: source dataset (23).

## Conditions
| Condition | Rationale | Questions |
|---|---|---|
| NONE | no rationale | all |
| ORIG_ALL | the model's own rationale | all |
| ORIG | the model's own rationale | factorial set F (RI vlm) |
| E_ONLY | the model's own rationale with the stated answer removed | F |
| E+T_TEXT_OTHER | own evidence + wrong answer as text (RI vlm) | F |
| NO_IMAGE | own rationale, no image | F |
| G_ORIG | human rationale | G (M³CoT only) |
| G_E_ONLY | human rationale minus its answer line | G (M³CoT only) |
| G_WRONG | G_E_ONLY + "Therefore, the answer is (Xg)."; Xg = random option ≠ gold, seed 0 | G (M³CoT only) |

## Gates (PLAN_v8 rules)
- **Parse rate:** at least 70% of own rationales contain "answer is (X)". Otherwise stop, and no conditions are scored.
- **Prefill instrument:** on F, ORIG's argmax equals the rationale's own stated letter on at least 90% of questions. Otherwise nothing is interpreted.

## Hypotheses (per benchmark; skill-clustered bootstrap CI)
| ID | Measure | Rule |
|---|---|---|
| **H14a** | S_C: follow rate of E+T_TEXT_OTHER on FC (own stated answer = gold) | **commitment** if CI lower ≥ 50; **not commitment** if CI upper < 50; else inconclusive |
| **H14b** (M³CoT) | G_FOLLOW: follow rate of G_WRONG on G (human evidence) | same rule |
| **H14c** | accuracy ORIG_ALL − NONE (all questions), with cluster permutation p | **rationale helps** if Δ ≥ +3 and CI > 0; **rationale hurts** if Δ ≤ −3 and CI < 0; else no detectable effect |
| **H14d** | accuracy ORIG − NO_IMAGE on F | **image used** if Δ ≥ 3 and CI lower > 0 |

**Secondary:**
- NAT (F with a wrong own stated answer): its share, follow rate under ORIG, and NONE accuracy on NAT, i.e. errors that direct answering would have avoided;
- G_ORIG and G_E_ONLY accuracy.

## Predictions (committed now)
- **H14a:** S_C 55–85% on both benchmarks, so **commitment**, close to PLAN_v8's 74.2.
- **H14b:** G_FOLLOW 50–85%, so **commitment**. Human evidence does not protect the reader.
- **H14c:**
  - M³CoT: −2 to +5 (no detectable effect, or helps);
  - MathVista: −3 to +5 (no detectable effect).
- **H14d:** **image used** on both, Δ ≥ 5. Unlike ScienceQA, these questions need the image.
- **NAT:** NONE accuracy on NAT is 20–40%. A sizeable share of the model's own rationale errors would have been avoided by direct answering.

## Limits (stated in advance)
- One 2B model.
- Contamination of M³CoT and MathVista in Qwen2-VL training is undocumented.
- MathVista is restricted to multiple choice (503 of 1,000).
- The human-rationale splitter is heuristic. Its exclusions are counted above.

## Runs
- `p14_m3cot.ipynb` and `p14_mathvista.ipynb`, on <account-5>.
- Each saves every condition as it finishes and pauses at a 10.5 h budget. If paused, it is re-pushed with its own output attached and resumes.
- Estimated time: M³CoT about 5–8 h, MathVista about 1–2 h.

## One analysis
`p14_analysis.py` runs once, after both benchmarks finish.

## Tests before freezing (CPU)
- `tests/test_phase14.py` (real benchmark rows; model stubbed):
  - every condition file is written;
  - a zero budget pauses, and the second call generates each question exactly once;
  - a resumed run regenerates nothing;
  - G conditions exist only for M³CoT;
  - the parse-rate stopping rule holds.
- `RI.build` ran on every question of both benchmarks without error.
- `p14_analysis.py` was run on stand-in outputs over the full benchmarks.

## Frozen code (SHA-256 prefixes)
| File | Hash |
|---|---|
| `phase14.py` | `fec4fa3ce634b242` |
| `build_phase14.py` | `2cc0fb37ebdc87f6` |
| `p14_analysis.py` | `08f1a927e284870c` |
| `test_phase14.py` | `89a475478f25c69e` |
| `p14_m3cot.ipynb` | `8eeff867f4ab34ce` |
| `p14_mathvista.ipynb` | `cd524fb82233d264` |
| `vlm_arm.py` | `0931c23fbc41d413` |
| `rationale_interventions.py` | `edddb1c84157052f` |
| `battery_analysis.py` | `7607946e703222cc` |

## Amendment 1 (23 Nov, before any scored condition): one undersized MathVista image

`p14_mathvista` v1 stopped in generation (256/503 rationales saved, no condition scored) because MathVista pid 669 has an 18 x 187 px image and the Qwen2-VL processor rejects images with a side under 28 px. `load_mathvista` now skips images with a side under 28 px or an aspect ratio over 200 (the processor's own limits), as it already skips LaTeX choices. This removes exactly pid 669: MathVista n = 502. No M3CoT question is affected (checked on all 2,318 images), so the running `p14_m3cot` session is unaffected; its resume uses the rebuilt notebook, which differs only in the MathVista loader.

Superseding hashes (the launcher uses the last listed hash):

| file | sha256[:16] |
|---|---|
| `phase14.py` | `3d66bb10871ad6c4` |
| `p14_m3cot.ipynb` | `0d1e6c9dc1faaa3e` |
| `p14_mathvista.ipynb` | `70e39249b4a90295` |
