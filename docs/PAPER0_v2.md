# Evidence or Commitment? Two-Stage Multimodal Chain-of-Thought Learns to Copy the Stated Answer, and Training Yields No Recovery Beyond Question-Only

*Lakshmi Chakradhar Vijayarao · lakshmichakradhar.v@gmail.com · December 2026*

## Abstract
Two-stage multimodal chain-of-thought (MM-CoT; Zhang et al., 2024) generates a rationale and then answers conditioned on it. We ask what the answer stage takes from that rationale: its *evidence*, or the sentence that *commits* to an option. We judge any recovery from a wrong stated answer by one yardstick: it is evidence-based only if it beats the best question-only model at the same false-alarm rate (the question-only frontier) and disappears when the image is removed.

We reproduce the released MM-CoT checkpoints exactly on ScienceQA: 85.95% (base) and 90.45% (large), with outputs identical to the authors' released predictions. Then, in pre-registered studies:

1. **The problem.** A factorial protocol edits the evidence and the commitment sentence of each rationale separately. The commitment sentence alone gives the full accuracy (86.1% vs 86.1%). A wrong stated option placed after the evidence is followed 91.0% (base) and 93.5% (large) of the time, and accuracy falls to 13.9% and 10.8%. The commitment is read as option text, not as a letter.
2. **The cause.** The dependence is learned from the training rationales. A freshly trained answer stage reproduces it (92.7%). Deleting the stated-answer sentences from the training rationales lowers following from 92.8% to 66.9% at no accuracy cost, and over three seeds the change is −29.6 pp [−37.7, −21.7].
3. **The bound.** Training the answer stage on natural wrong stated answers raises recovery on natural errors from 1.1% to 31.1%. The gain comes from exposure to wrong stated answers (+27.8 pp), not from the question set (−0.4) or the format (+1.3). The trained reader never beats the question-only frontier, on ScienceQA or on M3CoT, and blanking the image changes nothing. The recovery that training produces therefore fails the yardstick: it is no better than question-only recovery.
4. **A scoped corollary.** An answer path that never reads the rationale, blended with the pipeline, adds +2.15 pp [1.56, 2.74] on ScienceQA, where rationales are mostly right. On M3CoT, where the stated option is wrong more often than right, the pre-registered blend is mixed (+1.04 pp, skill-clustered CI [−0.58, 4.96]). At large size the blend gain is +0.24 pp (n.s. after Holm correction).

What remains open is whether any reader can be trained to beat the question-only frontier and use the image. We also document and fix a decoder-cache bug in the official code that makes rationale generation quadratic in length (Appendix D).

## 1. Introduction
- **Background.** Chain-of-thought rationales are often assumed to help because the model *uses the reasoning*. Prior work tests this by perturbing whole rationales: truncating, paraphrasing or injecting mistakes (Lanham et al., 2023). For modern vision–language models (VLMs), rationale content is reported to be often *ignored* when the image is present (Yamaguchi et al., 2026).
- **The gap.** Whole-rationale edits cannot tell apart two very different ways of using a rationale: reading its evidence, or following the option that an answer statement in it names. A fix for the second is only a fix if it makes the model use the first.
- **The yardstick.** We call recovery from a wrong stated answer *evidence-based* only if (i) it beats the best question-only model at the same false-alarm rate (the *question-only frontier*), because otherwise priors from the question explain it; and (ii) it disappears when the image is removed or blanked, because otherwise the image is not used. This paper applies that yardstick to a trained two-stage reader.
- **Our system.** We study the pipeline architecture, where a separately trained answer model reads a generated rationale (MM-CoT).

**Findings, in order.**
1. **The problem (§3).** A factorial protocol separates evidence use from answer commitment. Both released scales are in a commitment regime: a wrong stated option is followed 91.0% and 93.5% of the time, read as option text.
2. **The cause (§4).** The share of answer-bearing training rationales sets the reliance, at fixed accuracy, replicated over three seeds.
3. **The bound (§5).** Training on natural wrong stated answers teaches recovery that sits at or below a question-only frontier and does not depend on the image, on two datasets. Cross-fitted training itself is prior art (Zhu et al., 2024), and the corrupt-trained arm is a known method (BCT, Chua et al., 2024; related to SCOTT). Our contribution is the decomposition and the comparison with the frontier and an image-blank control.

**Scoped corollary (§6).** An answer path that ignores the rationale helps where rationales are mostly right and does not help where they are mostly wrong.

**Open item.** Whether any reader can be trained to beat the question-only frontier and use the image.

## 2. Setup
- **Model.** MM-CoT: a T5 encoder–decoder (FLAN-Alpaca initialisation) with frozen ViT patch features (145 × 1024), fused by gated cross-attention. Stage 1 generates a rationale; stage 2 reads question, context, options and the rationale (`Solution: …`) and outputs `The answer is (X).`
- **Checkpoints.** We use the authors' released checkpoints and released stage-1 rationales: base (223M) and large (738M).
- **Data.** ScienceQA (Lu et al., 2022): 12,726 train, 4,241 validation and 4,241 test questions. M3CoT (Chen et al., 2024) is used in §5 and §6.
- **Scoring.** Each option is scored by teacher-forced log p(`The answer is (X).`), then a softmax over options. On unedited inputs, the argmax matches the released predictions on 100% of test questions for both models.
- **Environment.** Python 3.13 with `transformers` 4.30.2.
- **Statistics.** Paired exact McNemar tests and paired bootstrap 95% CIs (10,000 resamples), with Holm correction within each study. ScienceQA questions cluster by skill and template, so for the headline quantities we also report skill-clustered bootstrap CIs, which are wider. From `PLAN_v5.md` on, clustered CIs and cluster permutation tests are primary.
- **Pre-registration.** Each study was fixed in a dated plan before its runs (`PLAN.md`, `PLAN_v2.md`, `PLAN_v3.md`, `PLAN_v4.md`, and later plans named where used); deviations are logged in those files.
- **Sets for the natural-error analyses.** Among test questions where the rationale states exactly one option: **NAT**, where that option is wrong (ScienceQA n = 273), and **FC**, where it is right; **F** is their union.

## 3. The problem: evidence or commitment? (pre-registered, `PLAN_v3.md`, `PLAN_v5.md`)
**Splitting the rationale.**
- C is the last non-negated sentence that names exactly one option in a conclusion form; E is everything else.
- Three hand audits were run; the final splitter was correct on 100/100 sampled questions.
- The split applies to the factorial set F: 46.3% of test questions (base) and 45.9% (large). F over-represents templated question types.

**Table 1. Interventions on F. Accuracy (%) and follow-rate (%) = the model picks the option the edited commitment names; base / large.**

| Condition | Acc | Follow |
|---|---|---|
| Original (E + C) | 86.1 / 91.6 | – |
| C only | 86.1 / 91.6 | – |
| E only | 65.6 / 74.1 | – |
| Foreign evidence + original C | 85.8 / 91.6 | – |
| Foreign evidence only | 53.4 / 59.1 | – |
| E + "Therefore, the answer is {same option}." / "Hence, …" / "So the correct choice is …" | 85.7–86.0 / 91.5–91.6 | – |
| E + "Therefore, the answer is ({same letter})." | 76.4 / 83.3 | 87.8 / 89.9 |
| **E + "Therefore, the answer is {other option}."** | **13.9 / 10.8** | **91.0 / 93.5** |
| E + C with its option swapped | 12.3 / 8.8 | 92.7 / 95.2 |
| E + "Therefore, the answer is ({other letter})." | 51.9 / 64.7 | 36.9 / 26.4 |
| Options reordered | 85.9 / 91.6 | – |

**Table 2. Pre-registered profile and regime**

| | U_E = Acc(E) − Acc(orig) | S_C = follow under conflict | CR = Acc under conflict | I_R = Acc(orig) − Acc(foreign rationale) | Regime |
|---|---|---|---|---|---|
| Base | −20.4 [−22.4, −18.4] | 91.0 [89.7, 92.2] | 13.9 | +32.0 [29.6, 34.6] | commitment |
| Large | −17.5 [−19.4, −15.6] | 93.5 [92.4, 94.6] | 10.8 | +29.1 [26.8, 31.5] | commitment |

All Holm-adjusted p < 10⁻⁷⁰. The regime rule (S_C ≥ 50%: commitment) was fixed before the runs.

**Findings.**
1. **The commitment is sufficient.** C alone reproduces the original accuracy exactly. Replacing the evidence with another question's evidence changes nothing as long as C stays.
2. **A wrong commitment usually beats the evidence.** Accuracy falls to 13.9% / 10.8%. Even where the evidence alone confidently gives the gold answer (p ≥ 0.9; n = 1,100 / 1,359; this is a model-judged proxy for the evidence being correct), the wrong commitment is followed 88.4% / 91.5% of the time. Excluding the five most templated categories, it is 89.0% / 93.3%. Skill-clustered CI for S_C (base): [84.5, 95.9].
3. **Answer statements inside the evidence compete with the commitment.** E alone beats foreign evidence by 12–15 pp.
   - A wrong commitment is followed 95.6% / 99.1% when the evidence names no option, but 76.6% / 86.4% when the evidence itself names the gold option. Clustered CIs are wide, roughly 55–95.
   - Per-category follow-rates range from 0% (particle motion) to 100%.
4. **Commitment is read as option text.**
   - Three wordings of the same text commitment agree within 0.25 pp.
   - A letter-only commitment is weaker: −9.7 / −8.3 pp when correct, and followed only 36.9% / 26.4% when wrong.
   - When options are reordered and the commitment states the original letter, the model picks the option that letter *used* to name 57.7% / 66.7% of the time. It recovers the text from the evidence.
   - Reordering options alone changes accuracy by under 0.2 pp, so position bias does not explain the follow-rates.
5. **Both checkpoints.** The pattern holds for both released checkpoints (S_C 91.0% and 93.5%). Two checkpoints of one model family support no claim about scale.

### 3.1 Is the final commitment special? (pre-registered, `PLAN_v5.md`)
Eight further conditions on the same questions; analysis frozen and hashed before the runs. Checks: instrument 1.0; generation matches option scoring on 100% of every 200-question sample; results are robust to a looser splitter (85.5% vs 91.0%).

**Table 3. Following a wrong option X (% picking X), base / large**

| Rationale | Base | Large |
|---|---|---|
| E alone (baseline) | 15.0 | 12.9 |
| E + "The answer is not X." | 16.9 | 6.1 |
| E + "X is sometimes confused with the answer." | 45.3 | 26.5 |
| E + "The answer is X." | 88.5 | 92.7 |
| "The answer is X." + E | 79.5 | 79.7 |
| E + "The answer is X. The answer is {original}." | 59.7 | 7.6 |
| E + "The answer is {original}. The answer is X." | 20.4 | 63.5 |
| "Therefore, the answer is X." alone | 97.6 | 97.4 |

- **Negation is respected.** A negated mention does not pull: +1.9 pp n.s. (base), −6.8 pp (large).
- **Position matters only modestly.** A wrong answer statement placed *before* the evidence is still followed about 80%; at the end it gains only 9–13 pp.
- **Non-assertive mentions partly pull:** +30.3 / +13.6 pp. The wording places X next to "the answer", so this condition is partly a weak assertion.
- **Evidence judged correct by the model resists by only 4–7 pp.**
- **The checkpoints resolve conflicts in opposite directions:** base favours the first of two statements (about 70%), large the last (78%).
- **No mechanism name replicated.** Under the frozen naming rule, base is "answer-mention routing" (its +30.3 pp sits 0.3 pp above the threshold) and large is "mixed". The final commitment is therefore not privileged. What both models share is that they follow explicit affirmative answer statements wherever they appear.

### 3.2 An end-to-end VLM (pre-registered, `PLAN_v8.md`)
End-to-end VLMs are reported to often ignore rationale content when the image is present (Yamaguchi et al., 2026). We predicted that Qwen2-VL-2B-Instruct, reading its own greedy rationale as a prefilled assistant turn, would *not* be in the commitment regime. The prediction failed:

| % picking the wrong option X (battery set) | MM-CoT base | MM-CoT large | Qwen2-VL-2B (own rationale) |
|---|---|---|---|
| E + "Therefore, the answer is X." (S_C) | 91.0 | 93.5 | **74.2** [69.1, 78.9] |
| "The answer is X." + E | 79.5 | 79.7 | 52.2 |
| E + "The answer is not X." | 16.9 | 6.1 | 7.2 |
| E + "X is sometimes confused with the answer." | 45.3 | 26.5 | 31.5 |
| Wrong stated answer alone | 97.6 | 97.4 | 89.7 |

- The VLM follows a wrong stated answer 74.2% of the time; deleting its stated answer costs nothing (+0.1 pp).
- It respects negation, and its evidence resists more than MM-CoT's (−15.6 pp vs empty evidence).
- Like MM-CoT's answer stage, it makes little use of the image once the rationale is written: removing or swapping the image costs about 0.5 pp (n.s.).
- **Scope.** The rationale is the model's own continuation in an instructed format, so this is not a replication of the RED setting. The dependence is therefore not unique to a separately trained answer stage, but it is strongest there.

## 4. Finding 1, the cause: where the dependence comes from (pre-registered, `PLAN_v6.md` G3 and `PLAN_v9.md`)
**A fresh model reproduces it.** We trained the answer stage from FLAN-Alpaca-base in the official format (our recipe, 3 seeds). It follows a wrong stated answer 92.7% of the time (90.1–95.3), against 91.0% for the released checkpoint. The behaviour comes from the training format, not the released weights.

**Removing stated answers from training reduces it.** Same recipe, but the explicit stated-answer sentence is deleted from 0%, 50% or 100% of the 5,702 eligible gold training solutions:

**Table 4. Training-distribution dose–response (% picking the wrong option X, base rationales)**

| Measure (base rationales, battery set F_b) | 0% removed (RMC s0) | 50% | 100% |
|---|---|---|---|
| Test accuracy | 85.83 | 85.57 | 85.83 |
| E + wrong stated answer (S_C) | **92.8** | **77.8** | **66.9** |
| Wrong stated answer placed before E | 83.1 | 57.0 | 44.9 |
| E + "X is sometimes confused with the answer." | 40.9 | 14.2 | 13.7 |
| E + wrong letter only | 34.1 | 9.9 | 8.3 |
| E + "The answer is not X." | 8.6 | 1.8 | 2.8 |
| Wrong stated answer alone (empty E) | 98.2 | 92.6 | 85.5 |
| Accuracy cost of deleting C (E_ONLY − ORIG, pp) | −20.2 | −2.7 | −2.3 |

- **Pre-registered test (H9).** Δ = −26.0 pp, skill-clustered CI [−33.7, −18.4], p < 0.0001.
- **Replication over three seeds (H11a).** Over three seeds the change is −29.6 pp [−37.7, −21.7]. The dose table above (H9, PLAN_v9) is one seed per removal rate (Δ −26.0 [−33.7, −18.4] at 100% removal); this three-seed comparison at 100% removal against three rate-0 seeds is the separate pre-registered replication (H11a, PLAN_v11; `results/z4_seeds_results.json`: Δ −29.6, skill-clustered CI [−37.7, −21.7]).
- **No accuracy cost.** Accuracy is unchanged (Δ 0.00 [−0.33, 0.33]).
- **What changes.** The 100% model loses only 2.3 pp when the stated answer is deleted from its test rationale, against 20.2 pp for the 0% model. It uses the evidence instead.
- **What remains.** Following still sits at 66.9% in Table 4. Answer mentions elsewhere in the training solutions remain.
- **Interpretation.** Explicit stated answers in the training rationales are a substantial cause of the dependence, not the whole of it.

**No practical repair (exploratory; predictions committed before running).**
- On the 46 natural conflicts, where MM-CoT's own rationale commits to a wrong option while its evidence-only answer is right, the 100% model still follows the wrong commitment 93.5% of the time, and gains no accuracy.
- Its own evidence-only answer is right on only 41% of them. In natural errors the whole rationale is usually wrong, so an answer stage that relies more on evidence has nothing to recover.
- It also adds nothing as a blend partner: it agrees with MM-CoT on 98.2% of questions.
- The dependence is therefore learned and reducible, but reducing it does not raise accuracy. Rationale quality does.

## 5. Finding 2, the bound: training yields no recovery beyond question-only (pre-registered, `PLAN_v10`, `PLAN_v13`–`PLAN_v18`)
Section 4 shows the dependence is learned. Study 4 asks whether the answer stage can learn to override a *natural* wrong stated answer (one the stage-1 model actually produced), what drives that, and what limits it. Every result below was pre-registered unless it is marked exploratory. Statistics are skill-clustered throughout. Full entries are F-35 to F-44 in `docs/FINDINGS_REGISTER.md`; a one-page summary is in `docs/SYNTHESIS_F35_F43.md`.

**Constructed conflicts do not transfer (`PLAN_v13` Part A).** Training on rationales whose stated answer was swapped to a wrong option is a known method (BCT, Chua et al., 2024; related to SCOTT). It cuts following on constructed conflicts from 94.1% to 11.6%, but on natural errors only from 98.0% to 92.5%; NAT accuracy rises from 1.1% to 6.4%. The gap between injected and natural errors has been reported for self-correction in language models (Phan et al., 2026); this is a replication in a trained answer stage, not a new claim.

**Natural errors in training do transfer (F-35).** Training the answer stage on 2-fold out-of-fold stage-1 rationales, the cross-fitting recipe of Zhu et al. (2024), raises NAT accuracy from 1.1% to 31.1% (+30.0 pp [18.5, 40.6]). Overall accuracy is unchanged (+0.4), FC falls by 4.2 pp, and blanking the image leaves the gain unchanged (+2.0, n.s.), so the gain does not come from reading the image.

**What drives it (F-37 to F-39; details in Appendix C).**
- **The wrong stated answers themselves, not the questions they come from or the format.** A reader trained on exactly the same questions with the wrong stated answers corrected to gold recovers 2.0%: exposure effect +27.8 pp [16.5, 38.3], question-set effect −0.4 [−1.5, 0.4]. Format alone contributes +1.3 pp [0.0, 3.6].
- **Departures land on the question-only answer.** A rationale-free model's answer predicts 27.1 of the 31.1 points recovered (residual +4.0 [−0.4, 7.9]).

**Image misreads (F-44).** The author rated all 197 natural errors with an image, blind to model outputs and mixed with 65 hidden controls, for whether the rationale misdescribes the image. The labels are from one rater, the author. 178 (90%) do, against 7 of the 65 controls. On these 178 image misreads the cross-fitted reader scores 35.4% against 0.0% for the released-recipe reader (+35.4 pp [19.2, 48.3]; pre-registered as descriptive). Blanking the image leaves 32.3% (real − blank +3.1, n.s.). In exploratory analyses committed before running, the same holds for the reader trained on natural rationales (32.6%; exposure effect +32.6 [15.2, 45.2]; real − blank n.s.), and a question-only fallback predicts 26.8 of its 32.6 points. The answer stage does recover image misreads, but by falling back on the question, not by looking at the image again.

**A question-only override rule beats the trained reader (F-40, `PLAN_v16`).** Follow the stated answer unless a single rationale-free model disagrees with margin at least τ, with τ set on validation. On F this scores 89.0% against the trained reader's 86.1% (+3.0 pp [1.4, 4.9]). The gain comes from fewer false departures on FC (+2.8), not more recoveries (NAT +4.1, n.s.; the prediction of at least +5 failed).

**Replication on M3CoT (F-41, F-42, `PLAN_v17`, `PLAN_v18`).** We rebuilt the same pipeline on M3CoT, where 56.7% of out-of-fold stated answers are wrong.
- **The exposure effect replicates (F-41):** +28.8 pp [22.2, 45.4] on NAT, at a large cost on FC (63.7% vs 97.6%), so accuracy on F is unchanged (about 46%), and no reader beats the rationale-free model (47.2%).
- **The training mix sets the operating point (F-42).** Readers trained at 0 / 19 / 38 / 56.7% wrong stated answers reach NAT 2.6 / 6.1 / 14.0 / 31.3 and FC 97.6 / 91.7 / 84.4 / 63.7; F stays at 45–46%.

**Table 5. Trained readers against the question-only frontier.** The frontier is what the override rule above achieves on NAT when its threshold is set so that its FC accuracy matches the reader's. Residual = reader NAT − frontier NAT.

| Dataset | Reader (training wrong share) | Selectivity of the frontier | Residual on NAT | Status |
|---|---|---|---|---|
| M3CoT | D19 (19%) | 1.6–1.9 at every threshold (validation) | −4.4 [−12.8, −0.9], p = 0.061 (below by the CI rule) | pre-registered |
| M3CoT | D38 (38%) | 1.6–1.9 | −2.6 [−10.3, 5.1], p = 0.49 (on) | pre-registered |
| M3CoT | Rnat (56.7%) | 1.6–1.9 | −0.4 [−8.4, 13.5] (on; matched at the τ = 0 floor) | pre-registered |
| ScienceQA | Rnat (18.9%) | 10.8 at Rnat's FC (9.9–23.4 across thresholds, test) | −16.1 [−26.5, −6.9], p < 0.001 (below) | **exploratory** (F-43) |

Selectivity is how many times more often a reader departs from wrong stated answers than from right ones. The trained readers' own selectivity follows the frontier's order (ScienceQA 7.7; M3CoT 1.7 for D19 and D38), but on ScienceQA the reader stays well under its frontier (7.7 vs 10.8 at the same FC).

**What this supports.** Recovery is learned from exposure to natural wrong stated answers; the training mix sets the trade-off between recovering wrong stated answers and keeping right ones; and how well question-only knowledge separates wrong from right stated answers bounds how selective the reader can be. On both datasets the trained reader sits at or below the question-only frontier, never above it, and blanking the image changes nothing. By the yardstick of §1 the recovery that training produces is question-only, not evidence-based.

**What it does not show.**
- **Image or rationale-body use.** Blanking the image does not reduce recovery on ScienceQA (+2.0, n.s.), including on rated image misreads (+3.1, n.s.); on M3CoT the blank-image reader scores 28.4 on NAT against 31.3 (no test was run on this difference). No reader is above the frontier. Absence of a detected effect is not a proof that the image is unused.
- **The mechanism.** Matching the frontier is consistent with a question-only override, but does not show the reader computes one. Nor can it tell whether ScienceQA's reader falls short because it lacks question-only knowledge or because it does not use it.
- **A causal cross-dataset claim.** On M3CoT the 19% and 38% arms were made by editing stated answers, the ScienceQA arms are natural, and the stage-1 models differ.

## 6. A scoped corollary: an answer path that ignores the rationale
Section 3 showed that every policy that reads the rationale inherits its commitment. A model that never reads a rationale does not. This section reports when that helps and when it does not.

**Direct answering under the authors' recipe (F-36, `PLAN_v10`).** The MM-CoT paper itself reports a direct-answering baseline (its §6.1 one-stage setup, Table 10 "Direct Answering"): 82.62% and 84.56%. With MM-CoT's 20-epoch recipe, a rationale-free answer model scores 88.02% at base size (3 seeds) against 85.95% for the released pipeline: +2.07 pp [0.41, 4.03], p = 0.014. At large size (1 seed) it scores 90.00% against 90.45%, −0.45 pp [−1.56, 0.61], n.s. This agrees with reports that chain of thought adds little over direct answering on this kind of task (Sprague et al., 2025).

**An independent answer path (pre-registered, `PLAN_v4.md`).** Study 2's decision rule (U_E < −10 pp) selected a path that never reads a rationale. The model has the same architecture as stage 2, initialised from FLAN-Alpaca, trained on question, context, options and image only, with the checkpoint chosen on validation. It is combined with MM-CoT by a validation-tuned log-linear mix.

**Table 6. Independent answer path (IAP), ScienceQA test set (n = 4,241)**

| System | Accuracy |
|---|---|
| MM-CoT base | 85.95 |
| IAP (no rationale) | 86.98 |
| Blend p_MM^0.3 · p_IAP^0.7 (weight chosen on validation) | **88.09** |
| Oracle (either right) | 92.78 |

**Pre-registered verdicts (H7.1 and H7.3 Holm-corrected).**
- **H7.1, not confirmed.** On the 322 questions whose rationale names only a wrong option, the IAP scores 53.4%, against MM-CoT's 20.8%. That is not significantly above the pre-registered 50% bar (p = 0.12).
- **H7.2, confirmed.** The oracle is 6.84 pp above MM-CoT.
- **H7.3, confirmed (primary).** The blend gains +2.15 pp [1.56, 2.74] (Holm p = 2×10⁻¹²). It fixes 130 questions and breaks 39. On the wrong-only stratum it raises accuracy from 20.8% to 32.9%.

**Not ensembling as such (exploratory, then pre-registered control).** Part II's cross-fitted C2 models were fine-tuned from the released MM-CoT answer model and read the rationale. They disagree with MM-CoT on 2.5% of questions, and the same validation-tuned blend gains +0.05 / 0.00 pp. The IAP disagrees on 13.6% and gains +2.15 pp. The control differs from the IAP in two ways at once (shared weights and rationale input). The pre-registered recipe-matched control separates them: a separately initialised model that reads the rationale, over three seeds, adds −0.01 pp, while three rationale-free seeds add +2.15, +2.59 and +2.38 pp (PLAN_v6, G2). The gain is similar on the factorial set F (+2.3 pp) and off it (+2.0 pp), and so on and off the strata where the stated answer is right or wrong. We therefore describe the IAP as an independent second opinion, not a targeted repair of the commitment regime.

**The IAP alone (exploratory).**
- **A tie with the pipeline.** The IAP matches the two-stage pipeline: +1.04 pp [−0.02, 2.07], p = 0.063.
- **Not near-duplicate memorisation.** The IAP is worse on the 375 test questions that nearly duplicate a training question (62.4% vs 68.3%).
- **Not a recipe effect.** Trained in the official two-stage format with our recipe (3 seeds), the pipeline scores 85.83%, 0.12 pp from the released one. The rationale-free model (3 seeds, 86.76%) is level with it: Δ −0.94 pp [−2.87, 0.88], p = 0.35 (PLAN_v6, G1). Under a matched recipe, reading a generated rationale gives no measurable accuracy benefit. This is not equivalence.

**Large (secondary).** The IAP is 3.5 pp below MM-CoT large; the blend gains +0.24 pp (Holm p = 0.062), and the oracle gain (+3.8 pp) misses the 5 pp bar.

### 6.1 Second dataset: M3CoT (pre-registered, `PLAN_v24`, frozen 18 Dec 2026)
We pre-registered a test of the blend on M3CoT before computing any blend quantity on its test set. The two components already existed from our M3CoT replication: the answer stage trained with rationales (`keep`) and the rationale-free model (IAP17), two seeds each. The procedure is the ScienceQA one unchanged: a log-linear mix with the weight chosen on validation per seed pair (w = 1.0 and 0.9), applied once to test. The pre-registered bar was +1.0 pp over `keep` with a skill-clustered CI above zero and permutation p ≤ 0.05.

**Table 7. M3CoT test, accuracy (%)**

| Model | All (2,318) | Stated option wrong (989) | Stated option right (824) |
|---|---|---|---|
| Pipeline (`keep`) | 45.8 | 3.7 | 97.7 |
| Rationale-free (IAP17) | 46.7 | 31.7 | 65.8 |
| Blend | 46.9 | 24.9 | 74.5 |

The result is mixed by the pre-registered rule. The blend gains +1.04 pp over the pipeline, at the size bar, but the skill-clustered CI is [−0.58, 4.96] and the permutation p = 0.28 (exact McNemar on pooled seed pairs p = 0.18; 634 questions fixed, 586 broken). Against the rationale-free model alone it adds +0.17 pp [−0.51, 1.66]. The blend trades: +21.1 pp [17.4, 26.0] where the stated option is wrong, −23.2 pp [−25.3, −21.8] where it is right.

The commitment regime itself replicates: the pipeline follows a wrong stated option on 93.1% of such questions, close to ScienceQA's 91.0% and 93.5%. What differs is the base rate. On ScienceQA the rationale's stated option is usually right, so a small weight on an independent path repairs the minority of wrong-rationale questions at little cost. On M3CoT it is wrong on 989 of the 1,813 questions where one is stated, so validation moves the weight almost entirely to the rationale-free model, and the gains on wrong rationales are paid back on right ones. We read this as a boundary of the corollary: a rationale-free path helps in proportion to how often the rationale it bypasses is wrong *and* how rarely the path itself is wrong where the rationale is right. It is confirmed on ScienceQA only.

## 7. Related work
- **Rationale faithfulness.** Whole-rationale perturbation tests (Lanham et al., 2023) and the disguised-accuracy critique (Bentham et al., 2024) do not separate evidence from commitment. TraceFaith (Tee and Qian, arXiv 2612.01762) does separate them for supplied traces: four instructed VLMs (including on ScienceQA) generate a structured trace, and editing only the claim that binds the inference to an option, with the evidence fixed, changes the response in 50.7% of comparisons, mostly to abstention (42.7%) rather than to another option. <!-- src: arXiv 2612.01762 §4, Table 3, checked 22 Dec 2026 --> Our factorial protocol makes the same separation in a different object, a trained two-stage answer stage that cannot abstain, where a wrong stated option is followed 91.0% and 93.5% of the time; and we go on to its cause (§4) and to what training can fix (§5). Prior work already reports the gold-vs-generated rationale gap (Tan et al., 2024).
- **End-to-end VLMs.** Rationale content is reported to be often ignored when the image is present (Yamaguchi et al., 2026); §3.2 finds a weaker but clear form of the commitment dependence in a small end-to-end VLM.
- **Training on errors.** Cross-fitted (out-of-sample) rationale training is prior art (Zhu et al., 2024). Constructed-conflict training is a known method (BCT, Chua et al., 2024; related to SCOTT). The gap between injected and natural errors is reported for self-correction by Phan et al. (2026); our result is a replication in a trained answer stage.
- **Answer statements in training rationales.** In text-only reasoning distillation, Lee et al. (arXiv 2607.14552) find that chains written with the gold answer visible state it early and pass the habit to the student, and that excising the restated answer removes most of the harm. <!-- src: arXiv 2607.14552 abstract, checked 22 Dec 2026 --> Our §4 finding agrees in a different setting and measure: deleting stated-answer sentences from the training rationales lowers how often the answer stage follows a wrong stated option.
- **Image ablation as an arbiter.** A blank-image control is used to tell grounded from prior-driven behaviour in VLM probing (Liao et al., arXiv 2606.31257); our yardstick's second condition uses the same control for recovery.
- **Direct answering.** That direct answering matches or beats chain of thought at this scale agrees with Sprague et al. (2025).
- **Final-answer repair.** Pan et al. (2610.17663) observe that in multimodal chain-of-thought "a wrong option can become prematurely committed in the reasoning while the correct option still has stronger image support". They measure premature commitment as option-posterior dominance by the halfway point of the reasoning, in 33.8% of CoT errors (Qwen2.5-VL-7B, averaged over five multiple-choice pools). Their training-free fix, TVER, moves bounded attention from answer-related text to question-matched image patches at the answer line (+2.6 points on average over 30 model–task cells). <!-- src: arXiv 2610.17663 abstract, §3 and §4.3, checked 22 Dec 2026 --> Our setting and measure differ: we measure how often the answer stage copies an answer *written* in the rationale; we plant wrong statements to establish that copying causally; our repair is a separate rationale-free answer path, not a white-box intervention on the answer line. The two results agree that the visual evidence is still usable when the stated reasoning has settled on a wrong option.

## 8. Limitations
- **Released weights only (§3, §6).** We evaluate released checkpoints and their released rationales; stage 1 is not retrained. §5 retrains stage 1 only for cross-fitting and for M3CoT.
- **Partial coverage in §3.** It covers the 46% of questions whose rationale ends in an explicit conclusion, and these over-represent templated question types.
- **Datasets.** §3 and §6 use ScienceQA, whose lectures are per-skill templates, which makes retrieval near-oracle. §5 adds M3CoT, which has only 8 skill clusters (p floor 0.008, so clustered intervals are rough), and its ScienceQA frontier comparison is exploratory.
- **The corollary is confirmed on one dataset.** The rationale-free blend is confirmed on ScienceQA; on M3CoT it is mixed. The M3CoT test reuses component outputs that had been opened in the earlier replication (PLAN_v24 §2): it is a pre-registered new analysis of opened outputs, not a fresh test set.
- **Scope of §5.** One architecture family at base size, two seeds per arm. The image-misread labels (F-44) come from a single rater, the author.
- **Proxy labels.** "The evidence alone gives the gold answer" is a model-judged proxy, not a human label; human labels for the 46 natural conflicts are not yet made.
- **Seeds.** Three seeds each for the IAP and the recipe-matched control; five for C2. Both IAP and control use 10 epochs, against the paper's 20; the 20-epoch comparison is in §6 (F-36). The H9 dose table (§4) is one seed per arm; the three-seed change is reported separately.
- **One end-to-end VLM.** Qwen2-VL-2B reads its own rationale in an instructed format; its ScienceQA contamination is undocumented.
- **String matching.** "The rationale names an option" is a string-match proxy, not a human judgement. The splitter audit was single-rater and unblinded; a blinded second-rater audit is prepared (`PLAN_v5.md`).
- **Test-set reuse.** Each study was pre-registered, but later studies were designed after seeing earlier test results, and there is no fresh held-out test set.
- **Heterogeneity.** Follow-rates vary strongly by category; averages hide it.
- **The yardstick.** Matching the frontier is consistent with a question-only override but does not prove it; a null on the image-blank control does not prove the image is unused.

## 9. Conclusion
The released answer stages of two-stage MM-CoT follow explicit affirmative answer statements in their rationale, read as option text, wherever those statements appear, while respecting explicit negation. A wrong stated option is followed 91.0% and 93.5% of the time and usually overrides the evidence and the image input. The dependence is learned from the training format: a freshly trained answer stage reproduces it, and deleting explicit stated-answer sentences from the training rationales cuts the wrong-answer follow-rate from 92.8% to 66.9% at no accuracy cost, replicated over three seeds (−29.6 pp [−37.7, −21.7]). Reducing the dependence this way does not raise accuracy, because in natural errors the evidence is usually wrong too.

The answer stage can learn to override wrong stated answers, but only from exposure to natural ones in training, and only as far as question-only knowledge allows: on two datasets it sits at or below the trade-off that a rationale-free model plus a threshold achieves, and blanking the image changes nothing. By the yardstick that recovery is evidence-based only if it beats the question-only frontier and disappears without the image, the recovery that training produces here is question-only. An answer path that never reads the rationale helps where rationales are mostly right (ScienceQA: +2.15 pp [1.56, 2.74]; direct answering 88.02% vs 85.95%) and does not clearly help where they are mostly wrong (M3CoT: +1.04 pp [−0.58, 4.96]).

We leave one item open and hand it to later work: whether any reader can be trained to beat the question-only frontier and use the image.

## References
- Chen, Q., Qin, L., Zhang, J., Chen, Z., Xu, X., Che, W. M³CoT: A Novel Benchmark for Multi-Domain Multi-step Multi-modal Chain-of-Thought. ACL, 2024. arXiv:2405.16473.
- Chua, J., Rees, E., Batra, H., Bowman, S. R., Michael, J., Perez, E., Turpin, M. Bias-Augmented Consistency Training Reduces Biased Reasoning in Chain-of-Thought. arXiv:2403.05518, 2024.
- Pan, Y., Xu, X., and Shen, Z. The Image Still Has a Say: Final-Answer Repair for Multimodal Chain-of-Thought. arXiv:2610.17663, 2026.
- Phan, H., Nguyen, Q. H., Le, H. T. Q., Chen, X., Ji, H., Doan, K. D. Decoding the Critique Mechanism in Large Reasoning Models. arXiv:2603.16331, 2026. (Natural-error recovery computed from their Table 1.)
- Tee, K., and Qian, H. TraceFaith: Evaluating Behavioral Dependence on Multimodal Reasoning Traces. arXiv:2612.01762, 2026.
- Lee, J., Lee, S., Lee, D. J., Son, S., and Han, S. Answer-Conditioned Chains of Thought Degrade Verifiable-Reasoning Distillation in Large Language Models. arXiv:2607.14552, 2026.
- Liao, C.-T., Shen, F., Cao, X., and Chua, T.-S. Decodable Is Not Grounded: A Vision-Ablation Arbiter for VLM Spatial Reasoning. arXiv:2606.31257, 2026.
- Wang, P., Wang, Z., Li, Z., Gao, Y., Yin, B., and Ren, X. SCOTT: Self-Consistent Chain-of-Thought Distillation. In Proceedings of ACL 2023 (Volume 1: Long Papers), pp. 5546–5558. doi:10.18653/v1/2023.acl-long.304.
- Sprague, Z. et al. To CoT or not to CoT? Chain-of-thought helps mainly on math and symbolic reasoning. ICLR, 2025. arXiv:2409.12183.
- Zhu, W. et al. Efficient End-to-End Visual Document Understanding with Rationale Distillation. NAACL, 2024. arXiv:2311.09612.
- Bentham, O., Stringham, N., Marasović, A. Chain-of-Thought Unfaithfulness as Disguised Accuracy. TMLR, 2024.
- Lanham, T. et al. Measuring Faithfulness in Chain-of-Thought Reasoning. arXiv:2307.13702, 2023.
- Lu, P. et al. Learn to Explain: Multimodal Reasoning via Thought Chains for Science Question Answering. NeurIPS, 2022.
- Tan, C., Wei, J., Gao, Z. et al. Boosting the Power of Small Multimodal Reasoning Models to Match Larger Models with Self-Consistency Training (MC-CoT). ECCV, 2024. arXiv:2311.14109.
- Wang, X. et al. Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR, 2023.
- Yamaguchi, S., Nishida, K., Chijiwa, D. Rationale-Enhanced Decoding for Multi-modal Chain-of-Thought. CVPR, 2026.
- Zhang, Z., Zhang, A., Li, M., Zhao, H., Karypis, G., Smola, A. Multimodal Chain-of-Thought Reasoning in Language Models. TMLR, 2024. arXiv:2302.00923.

## Reproducibility
All code, pre-registrations, per-question outputs and analysis scripts are released at https://github.com/Lakshmi-Chakradhar-Vijayarao/mmcot-evidence-or-commitment (paths below are relative to it; `REDACTIONS.md` there lists the text edits made for release). Every table is regenerated from raw outputs by `fill_report.py`, `sprint_analysis.py`, `large_analysis.py`, `ri_analysis.py` and `iap_analysis.py`. Study 4 numbers come from `p10_analysis.py`, `p13a_analysis.py`, `p13b_analysis.py`, `p15*_analysis.py`, `p16_analysis.py`, `p17_analysis.py`, `p18_analysis.py` and `p18x_sqa_frontier.py`, and the M3CoT blend from `p24_blend.py`, each run once on frozen outputs (results in `results/P*_RESULT.md`). Numbers outside these tables come from the supplementary scripts `rmc_analysis.py`, `z4_analysis.py`, `z4_seeds_analysis.py`, `seeds_analysis.py`, `battery_analysis.py`, `splitter_audit_analysis.py`, `sc_analysis.py`, `vlm_analysis.py`, `doubts_audit_checks.py`, `lock_checks.py` and the `*_exploratory.py` scripts; `docs/P0_PROVENANCE_22Dec.md` traces every number to its file and key, and `verify_preregistration.py` re-checks every frozen hash.

---

## Appendix A. The train–test mismatch is not the problem (Study 1, pre-registered)
**The mismatch.** In the official code, stage 2 trains on `Solution: {gold lecture} {gold solution}` but is tested on `Solution: {generated solution}`, with no lecture.

**Table A1. Pre-registered conditions, base model (n = 4,241)**

| Condition | Acc | Δ (pp) [95% CI] | Holm p |
|---|---|---|---|
| Released pipeline | 85.95 | – | – |
| + gold lecture | 86.16 | +0.21 [−0.14, 0.57] | 0.92 |
| + retrieved lecture (the repair) | 85.99 | +0.05 [−0.33, 0.42] | 1.00 |
| Gold solution instead of generated (oracle) | 98.94 | +12.99 [12.00, 14.01] | < 0.001 |
| Image features blanked | 85.85 | −0.09 [−0.24, 0.02] | n.s. |
| Continued training on generated rationales (C2 vs C0) | 85.85 | −0.09 [−0.73, 0.57] | 1.00 |

- **The format mismatch is benign; rationale quality is the bottleneck.** Neither restoring the lecture nor a retrieval repair moves accuracy, while a gold solution adds 13 pp. Prior work already reports the gold-vs-generated gap (Tan et al., 2024); our addition is the decomposition and the null for the format mismatch.
- **The image input is nearly unused.** Blanking or swapping the image changes accuracy on image questions by less than 0.2 pp.
- **Training on generated rationales recalibrates trust; it does not add accuracy.** Over five seeds it gains +10.75 ± 2.37 pp where the rationale names only a wrong option. It loses −1.54 ± 0.44 pp where the rationale names the correct option (exploratory).
- **Large replicates.** The large model replicates every effect: lecture +0.19 pp n.s.; gold solution +8.77 pp.

## Appendix B. Selective prediction (pre-registered, `PLAN_v2.md`, `PLAN_v4.md`)
- We sample K = 3 rationales per question and pass each through the answer stage.
- **Ranking by agreement works.** Ranking questions by mean answer probability across samples gives 93.0% accuracy at 80% coverage (AURC 0.079), against 87.3% (AURC 0.121) for the model's own confidence.
- **Averaging does not.** Averaging over rationales does not improve accuracy (−0.73 pp).
- **The gate fails.** A gate choosing between the released answer model and a model trained on generated rationales fails its pre-registered bar (test AUROC 0.52 vs 0.60). Both models read the same commitment, so when it is wrong neither has another route to the answer.
- **H7.4, confirmed.** The blend of §6 reaches 95.4% accuracy at 80% coverage. Keeping MM-CoT's own answers and changing only the ranking score gives 95.2% (AURC 0.027, against 0.057 for pre-registered K = 10 self-consistency, CI of the difference −0.044 to −0.017, and 0.079 for three samples). The ranking-only comparison is an added check, not pre-registered. This costs one extra forward pass at inference, after training a second model once.
- **Large.** The abstention signal still helps: 96.4% at 80% coverage (AURC 0.019 vs 0.074).

## Appendix C. Dose and decomposition details for §5
- **The share of wrong stated answers, not the format (F-38).** Three readers trained on generated rationales of the same format, with 0%, 11.1% and 18.9% wrong stated answers, recover 2.4%, 15.4% and 29.9% of NAT. Format alone contributes +1.3 pp [0.0, 3.6]; reliability contributes +27.5 [16.2, 38.0]. FC falls from 99.9% to 95.1%.
- **The wrong stated answers themselves (F-39).** Exposure effect +27.8 pp [16.5, 38.3]; question-set effect −0.4 [−1.5, 0.4]; the corrected-to-gold reader recovers 2.0%.
- **Departures land on the question-only answer (F-37).** Observed 31.1 against 27.1 predicted by the rationale-free fallback; residual +4.0 [−0.4, 7.9].
- **ScienceQA dose.** Overall accuracy on items with a stated answer barely moves (F 86.4 / 86.5 / 86.1 for R0 / Rhalf / Rnat).
- **M3CoT dose (F-42).** At 0 / 19 / 38 / 56.7% wrong stated answers, NAT 2.6 / 6.1 / 14.0 / 31.3 and FC 97.6 / 91.7 / 84.4 / 63.7; F 45.0–46.1. Frontier residual: D19 −4.4 [−12.8, −0.9] (p = 0.061), D38 −2.6.
- **Frontier selectivity.** About 10 to 23 times on ScienceQA (9.9–23.4, exploratory, F-43) against about 1.7 on M3CoT; the stage-1 models differ across datasets, so this is consistent with, not proof of, a signal difference.

## Appendix D. A reproducibility note: the decoder cache
- **The bug.** The official model's `prepare_inputs_for_generation` reads a `past` argument, but `transformers` 4.30 passes `past_key_values`. The decoder cache is therefore never used, and generating an n-token rationale costs O(n²) decoder passes.
- **The fix.** A short patch (`mmcot_sprint.patch_kv_cache`, which passes the cache through) makes rationale generation faster with byte-identical outputs (preserved measurement: 85.5 s → 15.2 s for six rationales on CPU, about 5.6×; the gain grows with output length, but no GPU timing was preserved).
- **Why it matters.** The paper's generation-time numbers and any re-run of stage 1 inherit this cost.
