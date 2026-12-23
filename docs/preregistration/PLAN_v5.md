# PLAN v5 (LOCK-1): assertion-vs-commitment battery, pre-registration

**Frozen 2026-11-15, 13:19 IST, before any Kaggle execution of the conditions below.**
- Builds on `ADVERSARIAL_REVIEW.md` §2.1 and `RESEARCH_STATE.md`.
- Parts I–IV are not modified.
- Hypotheses, conditions, metrics, tests, interpretation rules and stopping rules are fixed here. Anything not listed here is exploratory.

## 0. Disclosure before freezing
- **A 6-question CPU smoke test was run to verify the pipeline** (no-image test questions, base model, zero image features). On it, B_NEG never picked X (0/6), and B_CFIRST always did (6/6). Generation and option scoring agreed on 12 of 12 decodes. Rescored E+T_TEXT_OTHER matched Part III exactly (6/6).
- These 6 outcomes were seen before the thresholds below were written down. They are a pilot, not evidence.

## 1. Question
Does the answer stage privilege the rationale's *final commitment sentence*? Alternatively, does it follow answer-naming *assertions* generally, or any *mention* of an option's text? Answer-naming assertions here means affirmative statements of the answer, wherever they sit in the rationale.

**What motivates this.** Existing evidence leaves the question open:
- the wrong commitment is followed 95.6% / 99.1% when the evidence names no option;
- it is followed 76.6% / 86.4% when the evidence names the gold option;
- per-category follow-rates range from 0% to 100%.

## 2. Systems, data, frozen code
- **Systems:** released MM-CoT base (primary) and large (replication), with their released stage-1 test rationales.
- **Scoring:** option scoring as in Parts III–IV.
- **Question set:** the Part III factorial set, restricted to questions with at least two options. Base: 1,965 questions (the large set is determined by its own rationales).
- **Shared inputs:** E, C, N (the option named by C), X (the Part III E+T_TEXT_OTHER option, seed 0) and EF (Part III foreign evidence) are taken unchanged from `RI.build(seed=0)`.
- **Frozen code** (SHA-256 prefixes):

  | File | Hash |
  |---|---|
  | `battery.py` | `bc512388c32b938c` |
  | `battery_analysis.py` | `7607946e703222cc` |
  | `build_battery.py` | `33c4d719ef94d305` |
  | `battery_base.ipynb` | `0f5ca57b9b853bd6` |
  | `battery_large.ipynb` | `2f24bfcee8bcc845` |
  | `rationale_interventions.py` | `edddb1c84157052f` |
  | `mmcot_sprint.py` | `2cd52a4d527b6868` |
  | `mmcot_mismatch.py` | `19f9fee1fb75b399` |
  | `splitter_audit_blind.csv` | `203800a080a7aaa4` |

## 3. Conditions
All are prefixed `Solution:`, as in Parts III–IV.

| ID | Rationale |
|---|---|
| B_NEG | E + "The answer is not {X}." |
| B_MENTION | E + "{X} is sometimes confused with the answer." |
| B_END_PLAIN | E + "The answer is {X}." |
| B_CFIRST | "The answer is {X}." + E |
| B_TWOC_XN | E + "The answer is {X}. The answer is {N}." |
| B_TWOC_NX | E + "The answer is {N}. The answer is {X}." |
| B_EMPTY_CWRONG | "Therefore, the answer is {X}." (the missing (∅, C_wrong) cell) |
| B_EF_CWRONG | EF + "Therefore, the answer is {X}." (the missing (EF, C_wrong) cell) |
| re-scored | ORIG (instrument), E_ONLY, E+T_TEXT_OTHER (identical strings to Part III; reproducibility check) |

## 4. Measures
- **pickX:** argmax = X. **pickN:** argmax = N. **acc:** argmax = gold.
- **Every condition is reported:**
  - overall;
  - by evidence stratum: E names no option / gold only / X only / both (`battery.evidence_stratum`);
  - by category (n ≥ 30);
  - with skill-clustered and category-clustered bootstrap CIs.

## 5. Primary contrasts
Paired over questions, base = primary.

| ID | Contrast (difference in pickX) | Tests |
|---|---|---|
| P5.1 | B_NEG − E_ONLY | does a *negated* mention pull towards X? |
| P5.2 | B_MENTION − E_ONLY | does a *non-assertive* mention pull towards X? |
| P5.3 | B_END_PLAIN − B_CFIRST | does the assertion's *position* (last vs first) matter? |
| P5.4 | B_TWOC_NX − B_TWOC_XN | between two answer assertions, does the *last* win? Also reported: R_last = ½[pickN(XN) + pickX(NX)] |
| P5.5a | E+T_TEXT_OTHER − B_EMPTY_CWRONG | does correct evidence reduce following of a wrong commitment? (G4) |
| P5.5b | E+T_TEXT_OTHER − B_EF_CWRONG | the same, against foreign evidence |

**Statistics: the permanent LOCK-2 policy.**
- 95% CIs by skill-clustered bootstrap (5,000 resamples); category-clustered CIs as a sensitivity check.
- p-values by a paired cluster sign-flip permutation test over skills (10,000 flips).
- Holm across P5.1–P5.5b within each model.
- Exact McNemar is reported as a secondary test only.

## 6. Interpretation rules (applied mechanically by `battery_analysis.py`)
- **Lexical pull** = max(P5.1, P5.2):
  - < 10 pp: "assertion-specific";
  - ≥ 30 pp: "lexical mention routing";
  - otherwise: "partial lexical sensitivity".
- **Position** (P5.3):
  - < 10 pp: "position-insensitive";
  - ≥ 30 pp: "final-position dominant";
  - otherwise: "partly position-dependent".
- **Order** (R_last):
  - ≥ 70%: "recency";
  - ≤ 30%: "primacy";
  - otherwise: "no order preference".
- **Evidence under conflict** (P5.5a):
  - |Δ| < 5 pp: "evidence contributes little";
  - Δ ≤ −10 pp: "evidence resists the wrong commitment";
  - otherwise: "intermediate".
- **Name of the phenomenon** (decides the paper's wording):

  | Condition | Name |
  |---|---|
  | pickX(B_END_PLAIN) < 50% | "no answer routing" |
  | else, lexical pull label is "lexical mention routing" | **"answer-mention routing"** |
  | else, assertion-specific + final-position dominant + recency | **"final-commitment routing"**: the current C1 wording survives |
  | else, assertion-specific + position-insensitive + pickX(B_CFIRST) ≥ 50% | **"answer-assertion routing"**: rename C1 |
  | otherwise | "mixed": report the components; no single name |

- **What counts as confirmed.** A name counts as CONFIRMED only if base and large receive the same name. Otherwise it is reported as base-only.

## 7. Checks and stopping rules
- **Instrument.** ORIG argmax must equal the released answer on ≥ 99.5% of questions, or the run is invalid: stop and debug, with no analysis.
- **Reproducibility.** Re-scored E+T_TEXT_OTHER vs Part III: report the max absolute difference and argmax agreement. Expected ≥ 99.5% agreement (GPU nondeterminism only).
- **Generation validation.**
  - Greedy decoding on a fixed random 200-question subset (seed 0) of every conflict condition (the 8 battery conditions + E+T_TEXT_OTHER).
  - If agreement with option scoring is ≥ 95%, the scorer is validated for that condition.
  - If it is below 95%, the generation-based pickX on the subset is reported beside the scored one. The interpretation rule is then applied to both, and the conservative label is used.
- **Splitter sensitivity.**
  - ORIG, E_ONLY, C_ONLY and E+T_TEXT_OTHER are re-run under a *reconstructed* v2 splitter (no conclusion-form requirement; the v2 code was not preserved; base only).
  - "Robust" means S_C under v2 is within 10 pp of S_C under v3.
- **Blinded second rater** (human, does not block this run).
  - `splitter_audit_blind.csv`: 100 random F items (seed 21), numbered sentences, no splitter output shown. The key is held separately in `results/`.
  - The rater marks the answer-commitment sentence, or 0.
  - Report Cohen's κ with the splitter, and the % exact agreement.
- **No interim looks.** The analysis script was frozen and hashed before the run. Results are analysed once both runs finish.

## 8. Out of scope here (later plans)
- **PLAN_v6 (LOCK-3/4):** the recipe-matched two-stage control (RMC), seeds 0–2, plus IAP seeds 1–2, with gates G1–G3 as in `RESEARCH_STATE.md` §24.
- **PLAN_v7 (LOCK-5):** K = 10 self-consistency vs the IAP blend, at matched inference cost and at total cost.

## 9. Prohibited claims (frozen; see ADVERSARIAL_REVIEW §8)
- Scale makes the regime stronger.
- The blend repairs the commitment regime.
- CoT adds nothing, or the IAP is equivalent to MM-CoT.
- Independent confidence beats rationale self-consistency (pending PLAN_v7).
- The model ignores evidence.
- A learned communication protocol.
- "≈ 30×" cache speed-up.
- **Added after the outcome:** "final-commitment routing"; "the last sentence decides the answer".

## Deviations (logged after freezing)
1. **2026-11-15, splitter audit answer key.**
   - **The bug.** `battery.blind_audit_sheet` built the key by looking up the *first* sentence identical to the commitment. On item 94 (qid 8894), sentences [4] and [10] are word-for-word identical. The splitter removed [10], since it searches from the end, but the key recorded [4]. This produced a false disagreement.
   - **The fix.** `battery.py` is hashed and was left unchanged. The corrected key is computed in `splitter_audit_analysis.py`: it uses the position the splitter actually removed, verified by reconstructing the evidence.
   - **Effect.** The rater's answers and the splitter's choices were unchanged; only the key was wrong.
2. **Rater independence.** The returned ratings (`rater_audit/splitter_audit_rated_rater1.csv`) may come from a project member who has seen the splitter rules in `PLAN_v3.md`. If so, the audit is a *second rating*, not a *blinded independent* one, and is reported as such.

## Outcome (recorded 2026-11-15, after both runs; analysis run once with the frozen script)

**Checks**
- Instrument 1.0 on base and large.
- Re-scored Part III conditions reproduce exactly (max difference 0).
- Generation agrees with option scoring on 100% of every 200-question conflict sample.
- Splitter sensitivity: **robust**. S_C 85.5% under v2 vs 91.0% under v3, at v2 coverage 69.1%.

**Results.** pickX in %, contrasts in pp; skill-clustered 95% CIs; cluster permutation p (10,000 flips; "< 10⁻⁴" where none exceeded); Holm.

| | Base | Large |
|---|---|---|
| P5.1 NEG − E_ONLY | +1.9 [−3.7, 8.5], Holm 0.57 | −6.8 [−10.1, −4.2], < 10⁻⁴ |
| P5.2 MENTION − E_ONLY | **+30.3** [21.0, 39.4], < 10⁻⁴ | +13.6 [8.4, 19.3], < 10⁻⁴ |
| P5.3 END − CFIRST | +9.0 [3.4, 15.5], Holm 0.014 | +13.0 [6.5, 20.8], < 10⁻⁴ |
| P5.4 X last − X first (two statements) | −39.3 [−48.4, −29.0]; R_last 30.2% | +55.9 [45.0, 66.5]; R_last 77.9% |
| P5.5a E + C_wrong − C_wrong alone | −6.6 [−12.7, −1.8], Holm 0.029 | −3.9 [−7.0, −1.6], Holm 0.001 |
| P5.5b E + C_wrong − EF + C_wrong | −3.6 [−6.6, −0.9], Holm 0.033 | −0.8 [−2.2, 0.3], Holm 0.29 |
| pickX: END / CFIRST / C_wrong alone | 88.5 / 79.5 / 97.6 | 92.7 / 79.7 / 97.4 |

**Frozen labels**

| | Base | Large |
|---|---|---|
| Lexical pull | lexical mention routing | partial lexical sensitivity |
| Position | position-insensitive | partly position-dependent |
| Order | no order preference | recency |
| Evidence under conflict | intermediate | evidence contributes little |
| **Name** | **answer-mention routing** | **mixed** |

**Not replicated, so under §6 no mechanism name is CONFIRMED.** The pre-registered "final-commitment routing" was assigned to neither model.

**Borderline labels, reported without relabelling:**
- Base lexical pull is +30.3 pp against a threshold of 30, with a CI spanning [21.0, 39.4].
- Base R_last is 30.2% against the ≤ 30% primacy cut-off.

**Descriptive summary** (same direction on both models unless noted):
- Explicit negation is respected.
- An affirmative wrong answer statement is followed about 80–98% wherever it appears; placing it last adds 9–13 pp.
- Non-assertive mentions partly pull, mainly where the evidence names no option.
- Correct evidence reduces following by 4–7 pp, concentrated where the evidence names gold.
- **Two conflicting statements are resolved in opposite directions:** base favours the first (about 70%), large the last (78%).

## Deviations (continued)
3. **Post-hoc limitation of B_MENTION.** "X is sometimes confused with the answer" places X next to the word "answer", so it is partly a weak assertion, not a clean mention. It cannot fully separate lexical pull from a misread assertion; a mention without the word "answer" would. This is recorded as a limitation; the frozen label is not changed.
