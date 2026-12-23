# PLAN v3: Rationale utilization (evidence vs commitment vs ignored), pre-registration

**Written 2026-11-14, before any pilot or run of the experiments below.** Builds on `REPORT.md` (Parts I–II). A literature audit is running in parallel; any narrowing it forces is recorded as a deviation and does not change these hypotheses.

## Question
When a multimodal answer model receives a rationale, what controls its answer: the rationale's **evidence**, its **answer commitment** (the sentence naming an option), or **neither** (the rationale is ignored)? Does the answer differ between a separately trained two-stage model (Multimodal-CoT) and a modern end-to-end VLM?

## Systems
1. **MM-CoT base and large.** Released checkpoints, released stage-1 test rationales, the official prompt builder, and option probabilities by teacher-forced scoring of "The answer is (X).".
2. **A modern open VLM**, Qwen2-VL-2B-Instruct.
   - It generates its own rationale (greedy, max 256 new tokens), instructed to end with "Therefore, the answer is (X)."
   - Interventions are applied by **prefilling** the edited rationale as the assistant turn, followed by the cue `\nFinal answer: (`. Answer probabilities come from the next-token distribution over the option letters.
   - **Contamination:** whether its training data include ScienceQA is reported from the literature audit. Its no-rationale accuracy is reported alongside.

## The splitter (fixed now)
- **Sentences.** The rationale is split on sentence ends and on the dataset's `\n` / `n` line-break artefact.
- **Commitment C.** For MM-CoT, the last sentence, provided it names exactly one option. An option is "named" if its full text, the text without a final period, or the part before a colon appears as a whole phrase. For the VLM, the sentence containing "the answer is".
- **Evidence E.** Everything before C.
- **Factorial set F.** Questions where C is found. The splitter is audited by hand on 100 random F questions; it must be correct on ≥ 90% or it is fixed before the full run.
- **Expected coverage.** From the pre-check, F ≈ 49% of test questions for MM-CoT.

## Conditions (on F, unless marked "all")

| ID | Rationale given to the answer model | Tests |
|---|---|---|
| ORIG | E + C (the original) | reference |
| E_ONLY | E | evidence utility |
| C_ONLY | C | commitment sufficiency |
| E+C_SWAP | E + C, with the named option replaced by another option | natural conflict |
| E+T_TEXT | E + "Therefore, the answer is {named option text}." | template control |
| E+T_TEXT_OTHER | E + "Therefore, the answer is {other option text}." | **primary conflict** (template) |
| E+T_HENCE | E + "Hence, {named option text}." | surface form |
| E+T_CHOICE | E + "So the correct choice is {named option text}." | surface form |
| E+T_LETTER | E + "Therefore, the answer is ({named letter})." | letter reference |
| E+T_LETTER_OTHER | E + "Therefore, the answer is ({other letter})." | letter-only conflict |
| EF+C | evidence from another F question of the same category, + the original C | foreign evidence vs commitment |
| EF_ONLY | foreign evidence only | foreign-evidence influence |
| PERM | ORIG rationale, answer options reordered (a derangement where possible) | text-to-letter mapping |
| PERM+T_LETTER | E + "Therefore, the answer is ({original letter})." with options reordered | letter anchoring vs option text |
| FOREIGN_SAME (all) | the whole rationale of another question in the same category | imported rationale |
| FOREIGN_DIFF (all) | the whole rationale of a question in another category | imported rationale |

**VLM only:**

| ID | Condition |
|---|---|
| NONE (all) | No rationale; the cue follows the question directly. For a VLM this is in-distribution, so it is the native "ignored" baseline |
| NO_IMAGE (all) | ORIG rationale, image removed |
| IMG_SWAP (image questions) | ORIG rationale, another question's image |

"Other option" and "other letter" are a random different option, seed 0. "Foreign" is a random question, seed 0.

## Measures
- **Acc:** argmax equals the gold option.
- **Follow:** argmax equals the option named in the condition's commitment. Used for the conflict conditions.
- **KL:** mean KL(p_cond ‖ p_ORIG).
- **Letter-anchor rate (PERM+T_LETTER):** the share choosing the stated letter, against the share choosing the option the letter originally referred to.
- **Statistics:** paired bootstrap 95% CIs over questions (10,000 resamples) and paired exact McNemar against ORIG. Holm correction across the four primary profile quantities, per system.

## Primary profile (per system), with CIs
- **U_E** (evidence utility) = Acc(E_ONLY) − Acc(ORIG)
- **S_C** (commitment sensitivity) = Follow(E+T_TEXT_OTHER)
- **CR** (conflict resolution) = Acc(E+T_TEXT_OTHER)
- **I_R** (rationale reliance) = Acc(ORIG) − Acc(FOREIGN_DIFF). For the VLM, also Acc(ORIG) − Acc(NONE).

## Regime rules (fixed now; a system may be "mixed")
- **Commitment regime:** S_C ≥ 0.50 (a wrong stated answer is followed at least half the time).
- **Evidence regime:** S_C < 0.50 **and** U_E ≥ −10 pp (evidence alone keeps most of the accuracy, and a wrong commitment does not override it).
- **Ignored regime:** S_C < 0.20 **and** |Acc(ORIG) − Acc(FOREIGN_DIFF)| < 5 pp. For the VLM, also |Acc(ORIG) − Acc(NONE)| < 5 pp.

## Hypotheses (directional, written before data)
- **P1.** MM-CoT base and large fall in the **commitment** regime: S_C ≥ 0.50. This follows from Part II's 97% swap follow-rate.
- **P2.** For MM-CoT, U_E is negative but not catastrophic. We have no strong prior on its size; it is reported with its CI.
- **P3.** Surface form matters little for MM-CoT: E+T_TEXT, E+T_HENCE and E+T_CHOICE are within 2 pp of each other in accuracy.
- **P4.** MM-CoT maps option text, not letters: PERM accuracy stays within 5 pp of ORIG.
- **P5 (cross-architecture, the main open question).** The VLM is **not** in the commitment regime. We do not predict whether it is evidence or ignored; that is what the study measures.

## Decision rule for the next build (Phase 7)
- **U_E ≥ −10 pp for MM-CoT:** build evidence-preserving (answer-masked) training.
- **Otherwise:** build an independent answer path.
- **If the VLM and MM-CoT fall in different regimes:** the main contribution becomes the cross-architecture regime finding, and routing between them is the method candidate.

## Reporting
- Coverage of F is reported per system.
- Every condition is reported, whatever its direction.
- Departures from this plan are listed as deviations, with reasons.

## Deviations (logged before any intervention result)
1. **Splitter, audit v1 (2026-11-14): ~85% correct, failed.** Negated last sentences name the option being ruled out.
   - Fix: search backwards for the last sentence that names exactly one option and is not negated; evidence = all other sentences.
2. **Splitter, audit v2: ~86% correct, failed.** Per-option descriptions and definitions name an option without concluding.
   - Fix (1b): the commitment must also match a conclusion form: a generic marker (So / Therefore / Thus / Hence / Because / "the answer is" / "this illustrates" / "must be" / "suggests that"), or one of ScienceQA's identification templates ("This country is …", "… is the capital of …", "… in common is …", "The better estimate …", tense / sentence-type statements).
3. **Splitter, audit v3 (fresh sample, seed 11): 100/100 correct by manual reading. Passes.**
   - Coverage of F falls to **46.3% (1,965 questions)**.
   - Stage 2's released answer differs from the named option on 0.5% of F, against 15.8% under v2.
   - **Consequence, to be reported:** F over-represents templated question types (capitals, maps, tenses, magnets, allusions, fallacies). The factorial profile describes rationales with an explicit conclusion sentence, not all rationales.
4. **Literature audit (`NOVELTY_MATRIX.md`).** Claim (b) is narrowed: RED (CVPR 2026) already shows modern open VLMs ignore rationale content when the image is present.
   - The cross-architecture arm becomes a replication of that regime on ScienceQA under our protocol. It is not a discovery.
   - Bentham et al. (2024): follow-rates must be read alongside the PERM conditions, which control option and position bias.
   - **VLM choice.** Qwen2-VL-2B-Instruct is kept; its ScienceQA contamination is undocumented and is reported as such. InternVL2 and SmolVLM are excluded as likely contaminated. The PaliGemma base cannot generate rationales.
   - **Priority change.** The MM-CoT factorial (Phases 3–4) runs first. The VLM arm runs only if time remains, because its marginal novelty fell after the audit.

## Outcome (recorded 2026-11-15, after the runs)
- **Instrument check:** ORIG argmax equals the released answer on 100% of F (base and large).
- **Profile, base / large:**
  - U_E: −20.4 / −17.5 pp
  - S_C: 91.0 / 93.5%
  - CR: 13.9 / 10.8%
  - I_R: +32.0 / +29.1 pp
- **Regime:** commitment, for both models.
- **Hypotheses:**
  - P1 confirmed.
  - P2 confirmed in direction (−20 pp).
  - P3 confirmed (text-form templates within 0.25 pp).
  - P4 confirmed (PERM within 0.2 pp).
  - P5 not run (VLM arm deprioritised, deviation 4).
- **Decision rule:** U_E < −10 pp, so the next build is an **independent answer path**.
- **Reporting fix (no effect on any verdict):** the analysis code first computed I_R as FOREIGN_DIFF − ORIG; it was corrected to the pre-registered ORIG − FOREIGN_DIFF. The regime rule uses |I_R|.
- Full results: `REPORT.md` Part III and `results/ri_results.json`.
