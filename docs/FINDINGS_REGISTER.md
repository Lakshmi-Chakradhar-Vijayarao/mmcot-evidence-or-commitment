# Findings register (local master copy, 2026-11-15)

This file is the authoritative register. The online "Findings Register" doc is **stale as of the 15 Nov adversarial review** and should be updated from here.

**Status labels**
- CONFIRMED: pre-registered, passed its stated test.
- SUPPORTED: exploratory but strong, or replicated.
- HYPOTHESIS: plausible, untested.
- INCONCLUSIVE.
- REJECTED: the data contradict it.
- NOT CONFIRMED: pre-registered, failed its stated test.

**Common setup**
- ScienceQA test, n = 4,241 unless noted.
- Models: released MM-CoT base (223M) and large (738M), with their released stage-1 rationales.
- "B" = the released base answer stage.
- Statistics: paired exact McNemar, paired bootstrap 95% CIs (10,000 resamples unless noted), Holm within each study.

---

**F-01 · Exact reproduction**
- **Date:** 14 Nov
- **Claim:** The released base and large pipelines are reproduced exactly.
- **Experiment:** Part 0.
- **Result:**
  - base 85.95%, identical predictions on 4,241 / 4,241;
  - large 90.45%, 100% identical;
  - 0 input mismatches over 7,241 compared inputs.
- **Status:** CONFIRMED.
- **Limitations:** evaluation with released weights; no retraining.
- **What it rules out:** environment drift (Py 3.13, relaxed tokenizers pin).

**F-02 · The missing lecture costs nothing**
- **Date:** 14 Nov
- **Claim:** The train–test format mismatch (gold lecture + solution at training, generated solution only at test) does not cost accuracy.
- **Experiment:** Part I, H1.
- **Result:** +0.21 pp [−0.14, 0.57], Holm p = 0.92. Large: +0.19, p = 0.26.
- **Status:** CONFIRMED (H1 not supported, as pre-registered).
- **What it rules out:** lecture absence as the cause of stage-2 errors.
- **What it does not rule out:** lecture effects on stage 1.

**F-03 · Retrieval repair does nothing**
- **Date:** 14 Nov
- **Claim:** Restoring a TF-IDF-retrieved training lecture does not help.
- **Experiment:** Part I, H2a; truncation-trimmed variant.
- **Result:** +0.05 pp, Holm p = 1.00. Trimmed variant: +0.19, p = 0.057. Large: +0.09.
- **Status:** CONFIRMED (no effect).
- **Note:** retrieval is near-oracle; it equals the gold lecture for 84.1% of questions with one.

**F-04 · The lecture acts as a topic cue only**
- **Date:** 14 Nov
- **Claim:** The model reads the lecture as a topic cue, not as content.
- **Experiment:** Part I, H2b/H2c.
- **Result:**
  - other-subject lecture −1.84 pp; other-skill −0.83 pp;
  - relevant vs other-subject lecture +1.89, Holm p < 0.001;
  - relevant vs its own shuffled words +0.21, p = 0.43.
- **Status:** CONFIRMED (H2b); H2c not supported.
- **Interpretation:** the model notices off-topic lectures but uses no lecture content beyond topic.

**F-05 · Rationale quality is the bottleneck**
- **Date:** 14 Nov
- **Claim:** The quality of the rationale is what limits accuracy.
- **Experiment:** Part I oracle 2×2.
- **Result:** gold solution instead of generated: +12.99 pp [12.00, 14.01]. Large: +8.77.
- **Status:** CONFIRMED (oracle, diagnostic).
- **Limitations:** gold solutions name the answer 71.1% of the time, so the oracle includes label leakage.
- **Prior art:** MC-CoT already reports a gold-vs-generated gap. Novel here is only the decomposition against the lecture null.

**F-06 · The answer stage barely uses the image**
- **Date:** 14 Nov
- **Claim:** The answer stage makes almost no use of its image input.
- **Experiment:** Part I image checks.
- **Result:** image questions (n = 2,178): blank −0.18 pp (p = 0.29), swap −0.14 pp (p = 0.51). Large: −0.14 n.s.
- **Status:** CONFIRMED (null).
- **Limitations:** answer stage only, not stage 1. Images still reach it through the rationale and the captions.
- **Data note:** "blank" features are not truly neutral, because the W_h bias produces a constant vector.

**F-07 · The answer follows the option the rationale names**
- **Date:** 14 Nov
- **Claim:** Accuracy is set by which option the generated rationale names.
- **Experiment:** Part I E1 (exploratory).
- **Result:**
  - names the correct option: 92.35% (n = 2,785);
  - names neither: **88.71%** (n = 1,134);
  - names only a wrong option: **20.81%** (n = 322).
- **Status:** SUPPORTED (stratified, observational).
- **What it does not rule out:** that hard questions produce both wrong rationales and wrong answers. F-12 settles this causally.

**F-08 · Training on generated rationales recalibrates trust**
- **Date:** 14 Nov
- **Claim:** Continued training on generated rationales (C2 vs C0) shifts how far the model trusts the rationale, without adding accuracy.
- **Experiment:** E2, five seeds (exploratory).
- **Result:**
  - wrong-only rationales: +10.75 ± 2.37 pp;
  - correct-naming rationales: −1.54 ± 0.44 pp;
  - every seed p ≤ 0.001;
  - overall +0.02 ± 0.29; pre-registered H5: −0.09, Holm p = 1.0.
- **Status:** SUPPORTED (replicated over seeds, not pre-registered).
- **Interpretation:** a trust trade-off, not a repair.

**F-09 · Data-quality diagnostics**
- **Date:** 14 Nov
- **Claim:** The data and code carry several hygiene problems.
- **Result:**
  - truncation of 15.8% of training inputs, from T5's 512-token limit cutting the end;
  - 256 distinct lectures for 12,726 training questions;
  - 99.9% of non-empty test lectures appear verbatim in training;
  - 8.8% exact duplicates (test question text in training);
  - the answer text appears in 71.1% of gold solutions and 65.7% of generated rationales.
- **Status:** CONFIRMED (descriptive).
- **Causal?** No. Truncation does not explain the lecture null (F-03).

**F-10 · Averaging over sampled rationales hurts**
- **Date:** 14 Nov
- **Claim:** Averaging over sampled rationales improves accuracy.
- **Experiment:** Part II Q1, K = 3, T = 1.0.
- **Result:** −0.73 pp [−1.30, −0.19], Holm p = 0.056.
- **Status:** NOT CONFIRMED (the direction is harmful).
- **Note:** 58.7% of questions have all three samples identical.

**F-11 · Label-free gate between policies: no-go**
- **Date:** 14 Nov
- **Claim:** Label-free signals can predict whether B or C2 is right.
- **Experiment:** Part II Q2/Q3, cross-fitted.
- **Result:**
  - test AUROC 0.527 / 0.512 (mean 0.519), against a 0.60 bar;
  - gate 86.06 / 85.95 vs the 87.10% cross-fitted ceiling, all Holm p = 1.0;
  - the gate was fitted on only 35–52 disagreements, so it is low-powered.
- **Status:** NOT CONFIRMED (pre-registered no-go).
- **Interpretation:** both policies read the same commitment (see F-12, F-19).

**F-12 · A swapped option is followed**
- **Date:** 14 Nov
- **Claim:** Swapping the option named in the rationale makes the answer follow it.
- **Experiment:** Part II corruptions.
- **Result:**
  - B follows the swapped option on **96.99%** of 1,728 questions; accuracy on them falls from 87.9% to 10.5%;
  - C2A 95.95%, C2B 96.06%;
  - other-question rationale: accuracy 63.0%;
  - shuffled: 74.7%; truncated: 74.9%.
- **Status:** SUPPORTED (pre-registered as a diagnostic).
- **Wording:** "strong behavioural dependence on the option the rationale names".

**F-13 · Agreement among samples is a strong abstention signal**
- **Date:** 14 Nov
- **Claim:** The marginal probability across sampled rationales flags likely errors.
- **Experiment:** Part II Q4.
- **Result:**
  - 93.0% accuracy at 80% coverage, against 87.3% for B's own confidence;
  - AURC 0.079 vs 0.121, difference CI [−0.050, −0.035];
  - ECE 0.088 vs 0.135.
- **Status:** CONFIRMED.
- **Prior art:** close to self-consistency (Wang et al.).

**F-14 · The commitment regime (Part III)**
- **Date:** 15 Nov
- **Claim:** In MM-CoT, a wrong stated option is followed even when the evidence is correct.
- **Experiment:** PLAN_v3, P1. Set F: base 1,965 questions (46.3%), large 1,947 (45.9%). Instrument 1.0.
- **Result:** S_C (follow-rate under E + "Therefore, the answer is {other}") = **91.0%** [89.7, 92.2] base, **93.5%** [92.4, 94.6] large; CR = 13.9% / 10.8%.
- **Status:** CONFIRMED.
- **Clustered CIs [15 Nov review]:** skill [84.5, 95.9] (base); category [82.6, 96.7] base / [85.8, 98.2] large.
- **By evidence stratum:**
  - evidence names no option: 95.6% / 99.1%;
  - evidence names the gold option: 76.6% / 86.4% (wide CIs);
  - per-category range 0–100% (particle motion 0%, genes to traits 58%).
- **Limitations:** F over-represents templated question types. "Evidence ignored" is too strong: see ADVERSARIAL_REVIEW §2.1 (H-lex, H-cat).

**F-15 · The commitment sentence is sufficient**
- **Date:** 15 Nov
- **Claim:** The commitment sentence alone gives the full accuracy.
- **Experiment:** Part III, C_ONLY and EF+C.
- **Result:** C_ONLY 86.11 vs ORIG 86.06 (base), 91.58 vs 91.58 (large). Foreign evidence + C: 85.8 / 91.6.
- **Status:** SUPPORTED (pre-registered condition, no specific hypothesis).
- **What it rules out:** that the evidence adds information once C is present.
- **Update (F-28):** C need not be final. A wrong answer statement placed *first* is still followed about 80%.
- **Caveat:** whether C is special as a *commitment*, or simply the strongest answer assertion, is unresolved (H-lex). Needs the NEG / C-FIRST conditions.

**F-16 · The evidence carries information, but U_E is confounded**
- **Date:** 15 Nov
- **Claim:** Evidence utility U_E is negative.
- **Experiment:** Part III, P2.
- **Result:**
  - U_E = −20.4 pp [−22.4, −18.4] base, −17.5 pp large;
  - evidence alone beats foreign evidence by 12–15 pp (65.7 vs 53.4).
- **Status:** CONFIRMED in direction.
- **Caveat:** HYPOTHESIS that U_E mixes removal and selection. F-07 shows natural no-commitment rationales score 88.7%. See AUDIT §3.

**F-17 · Text wording doesn't matter; letters vs text does**
- **Date:** 15 Nov
- **Claim:** The connective wording barely matters, but referring to the option by letter does.
- **Experiment:** Part III, P3.
- **Result:**
  - three text templates within 0.25 pp (base) and 0.10 pp (large);
  - a letter-form commitment costs 9.7 / 8.3 pp;
  - a wrong letter is followed only 36.9% / 26.4%.
- **Status:** CONFIRMED (P3). The letter effect is SUPPORTED.
- **Caveat:** also consistent with lexical option-text matching (H-lex).

**F-18 · The model reads option text, not letters**
- **Date:** 15 Nov
- **Claim:** The model maps the commitment's option text, not its letter.
- **Experiment:** Part III, P4.
- **Result:**
  - reordering the options changes accuracy by −0.2 / +0.05 pp;
  - with the original letter on reordered options, the model picks the option the letter *used to* name 57.7% / 66.7% of the time, and the stated letter 38.1% / 27.8%.
- **Status:** CONFIRMED (P4).
- **What it rules out:** position bias as the source of the follow-rates (cf. Bentham et al.).
- **What it does not rule out:** lexical matching of option text (H-lex).

**F-19 · A rationale-free model matches the pipeline (Part IV)**
- **Date:** 15 Nov
- **Claim:** A model with the same architecture that never reads a rationale matches the pipeline.
- **Experiment:** PLAN_v4 exploratory head-to-head. IAP: FLAN-Alpaca init, 10 epochs, lr 5e-5, batch 8, seed 0.
- **Result:**
  - IAP 86.98% vs 85.95%: +1.04 pp [−0.02, 2.07], p = 0.063;
  - validation 85.36 vs 85.48;
  - IAP is *worse* on 375 near-duplicates (62.4 vs 68.3).
- **Status:** SUPPORTED as a tie; INCONCLUSIVE as "CoT adds nothing".
- **Skill-clustered CI:** [−0.72, 2.91].
- **Prior art:** expected from Sprague et al. (ICLR 2025), LLaVA (2023) and Zhang et al. (ACL 2025). Novel only as a correction of MM-CoT's Table 6.
- **What it does not rule out:** a recipe effect. The paper's direct-answer ablation scores 82.62%.

**F-20 · Blending the two models adds 2.15 pp**
- **Date:** 15 Nov
- **Claim:** A blend of MM-CoT and the IAP beats MM-CoT.
- **Experiment:** PLAN_v4, H7.3 (primary).
- **Result:**
  - w = 0.7 (chosen on validation): 88.09%;
  - +2.15 pp [1.56, 2.74], Holm p = 2.4×10⁻¹²;
  - 130 questions fixed, 39 broken;
  - wrong-only stratum 20.8 → 32.9%;
  - gain +2.3 pp on F, +2.0 pp off F.
- **Status:** CONFIRMED.
- **Skill-clustered CI:** [1.10, 3.52].
- **Wording:** a second opinion, not a repair of the commitment regime. Close prior art: MoRE (2023), MoT cascades (ICLR 2024).

**F-21 · The blend's confidence is the best abstention signal**
- **Date:** 15 Nov
- **Claim:** Ranking MM-CoT's answers by the blend's confidence beats Part II's three-sample signal.
- **Experiment:** PLAN_v4, H7.4, plus a ranking-only check (added).
- **Result:**
  - 95.43% at 80% coverage (blend answers);
  - ranking-only on MM-CoT's own answers: 95.20%, AURC 0.027, vs Part II 0.079 (difference CI [−0.061, −0.042]).
- **Status:** CONFIRMED (H7.4). The ranking-only comparison is SUPPORTED **only against a K = 3 baseline** (58.7% of questions have identical samples). A K = 10 self-consistency comparison is required (Welch et al. 2026).
- **Cost:** one extra forward pass at inference, after about 3 GPU-hours of training.

**F-22 · The new model on wrong-only rationales**
- **Date:** 15 Nov
- **Claim:** The IAP scores at least 50% where the rationale names only a wrong option.
- **Experiment:** PLAN_v4, H7.1.
- **Result:** 53.4% (n = 322), one-sided binomial p = 0.12 vs 50%. MM-CoT scores 20.8%.
- **Status:** NOT CONFIRMED.

**F-23 · Not just ensembling, but the cause is unresolved**
- **Date:** 15 Nov
- **Claim:** The blend gain needs a second model that disagrees with MM-CoT.
- **Experiment:** Part IV exploratory control.
- **Result:**
  - blending with C2 (fine-tuned from MM-CoT and reading the rationale) gives +0.05 / 0.00 pp; C2 disagrees with MM-CoT on 2.5%;
  - IAP: +2.15 pp, disagreeing on 13.6%.
- **Status:** SUPPORTED that ensembling as such is not enough. INCONCLUSIVE on the cause: shared weights and rationale input are confounded.

**F-24 · The large model doesn't benefit from the blend**
- **Date:** 15 Nov
- **Claim:** The blend also helps MM-CoT large.
- **Experiment:** PLAN_v4 secondary.
- **Result:**
  - blend +0.24 pp, Holm p = 0.062;
  - oracle +3.8 pp (below the 5 pp bar);
  - abstention 96.4% at 80% coverage, AURC 0.019 vs 0.074.
- **Status:** NOT CONFIRMED (accuracy); SUPPORTED (abstention).

**F-25 · Decoder-cache bug**
- **Date:** 14 Nov
- **Claim:** The official `prepare_inputs_for_generation` reads `past`, while transformers 4.30.2 passes `past_key_values`, so the decoder cache is unused.
- **Experiment:** local and Kaggle checks.
- **Result:**
  - patched outputs are identical: 6/6 rationales locally, 64/64 on Kaggle, 24/24 answers;
  - preserved timing: 85.5 → 15.2 s (CPU, n = 6);
  - the "≈ 30×" GPU figure is not preserved.
- **Status:** CONFIRMED (bug and equivalence); SUPPORTED (speed-up size).
- **Type:** engineering / reproducibility, not a scientific finding.

**F-26 · The "learned communication protocol" framing**
- **Claim:** Stage 1 and stage 2 learned a hidden communication protocol.
- **Evidence:** none. The two stages were trained separately on human-written rationales, and no test for a protocol was run. The evidence (F-15, F-17, F-18) fits a simpler reading: the answer stage reads the option text named in the last sentence, i.e. label leakage.
- **Status:** speculation (class D). Do not use this framing.

**F-27 · Second-rater splitter audit**
- **Date:** 15 Nov
- **Claim:** The v3 splitter picks the sentence a human reader sees as the answer commitment.
- **Experiment:** PLAN_v5 §7. 100 random F items (seed 21), sentences numbered, splitter output hidden.
- **Result:** 100/100 agreement, after correcting a key-generation bug (PLAN_v5 deviation 1). Cohen's κ = 1.00 on items, on the 74 multi-sentence items, and on 377 sentences.
- **Status:** SUPPORTED, with two limits:
  - the rater may not be independent of the project (deviation 2);
  - the audit measures **precision only**: it samples F, where the splitter found a commitment, so it cannot detect rationales outside F that contain one (missed commitments).
- **Other limits:** 26% of items are one-sentence rationales and many are templated, so agreement is expected to be high.
- **Next step:** a rater outside the project, plus a 50-item sample from outside F to estimate recall.

**F-28 · Assertion battery (PLAN_v5, LOCK-1)**
- **Date:** 15 Nov
- **Claim:** The rationale's final commitment sentence is privileged ("final-commitment routing").
- **Result:** NOT CONFIRMED on either model. The frozen labels are "answer-mention routing" (base, borderline at +30.3 vs 30) and "mixed" (large). No name replicated.
- **Descriptive findings** (pre-registered conditions):
  - explicit negation is respected: base +1.9 n.s., large −6.8;
  - an affirmative wrong statement is followed about 80% even when placed first, and 88–93% at the end;
  - a non-assertive mention pulls +30 / +14 pp (confounded by the word "answer");
  - evidence reduces following by 4–7 pp;
  - conflict between two statements: **base primacy (about 70% first) vs large recency (78% last)**.
- **Checks:** instrument 1.0; generation = scoring on 100%; splitter robust.
- **Status:** CONFIRMED as a negative result for the final-commitment wording.
- **H-lex:** REJECTED for explicit negation, partly supported for mentions.
- **New open question:** which order rule a retrained answer stage learns (add the two-statement pair to RMC).

**F-29 · Doubts audit (exploratory, existing outputs; `doubts_audit_checks.py`)**
- **Date:** 15 Nov
- **U_E is partly an artefact.** 31% of F has empty evidence (one-sentence rationales). U_E with non-empty evidence is −10.4 / −8.7, and −7.3 / −7.6 outside templated categories. The PLAN_v4 decision rule was triggered by the confounded −20.4; on large, non-empty U_E would have selected the other branch. Disclosed; Phase 7 stands on its own pre-registration.
- **Natural conflicts reproduce the stress test.** Where the model's own rationale commits to a wrong option and the evidence alone points to gold, the wrong commitment is followed 93.5% (n = 46) / 86.1% (n = 36).
- **Project-wide Bonferroni (21 tests).** Large H7.3 and base PLAN_v5 P5.3, P5.5a and P5.5b lose significance; all other headline tests survive.
- **Near-duplicates.** The IAP − MM difference is not reliable (p = 0.055). Both models do worse on duplicates (≈ 65% vs ≈ 88%).
- **Status:** SUPPORTED (exploratory). Full table in `docs/audit/DOUBTS_AUDIT.md`.

**F-30 · Recipe-matched control (PLAN_v6, gates G1–G3)**
- **Date:** 16 Nov
- **Design:** FLAN-Alpaca-base plus new fusion, trained in the official stage-2 format with the IAP's recipe; 3 seeds each for the RMC and the IAP.
- **G1, "no measurable accuracy benefit":** RMC 85.83% vs IAP 86.76%. Δ −0.94 pp [−2.87, 0.88], p = 0.35. The RMC lands 0.12 pp from the released pipeline, so our recipe reproduces the authors' accuracy and the F-19 tie is not a recipe artefact.
- **G2, "rationale-reading partner redundant":** a separately initialised model that reads the rationale adds −0.01 pp to the blend. Three rationale-free seeds add +2.15 / +2.59 / +2.38 pp, all with CIs above 0. This resolves the F-23 confound (shared weights vs rationale input): the gain requires a partner that does not read the rationale. The rationale-free partner also differs in input, so this is not a mechanism for *which* errors it fixes.
- **G3, "arises from the training format":** retrained models follow a wrong stated answer 92.7% (90.1–95.3) of the time, vs 91.0% for the released checkpoint. The behaviour is reproduced by the training format, not specific to the released weights.
- **Status:** CONFIRMED (pre-registered).
  - **H-E: SUPPORTED within scope.** Generated rationales add no measurable accuracy over direct answering under a matched recipe; gold rationales still add +13 pp (F-05).
  - **H-F: SUPPORTED.**
  - **H-opt:** consistent, not yet tested causally (Z4, PLAN_v9).
- **Limits:**
  - one dataset, base size;
  - 10 epochs vs the paper's 20, the same for both arms;
  - "no measurable benefit" is not equivalence: the CI allows up to +0.88 pp for the rationale.

**F-31 · Blend vs self-consistency for abstention (PLAN_v7, H8)**
- **Date:** 16 Nov
- **Result:** "blend better". Ranking MM-CoT's answers by the blend's confidence gives AURC 0.027, against 0.057 for K = 10 self-consistency (probability-mean; difference −0.030, skill CI [−0.044, −0.017]) and 0.064 for K = 10 vote. Accuracy at 80% coverage: 95.2 vs 93.8%.
- **Cost:** 1 extra answer pass vs 10 rationale generations plus 11 answer passes per question; the blend needs a one-off training run (about 2.9 GPU-hours).
- **Status:** CONFIRMED (pre-registered). Claim allowed: "on ScienceQA, one pass of a rationale-free model is a better abstention signal for MM-CoT base than K = 10 rationale self-consistency, at lower inference cost".
- **Limits:** T* = 1.0 is at the grid edge; base model and ScienceQA only.

**F-32 · Training-distribution dose–response (Z4, PLAN_v9, H9)**
- **Date:** 16 Nov
- **Design:** the RMC recipe, with the explicit stated-answer sentence deleted from 0 / 50 / 100% of the 5,702 eligible gold training solutions. One seed per arm; the 0% arm is RMC seed 0.
- **Result:** following a wrong stated answer falls from 92.8% to 77.8% to 66.9%. Δ −26.0 pp [−33.7, −18.4], p < 0.0001. Test accuracy is unchanged: 85.83 / 85.57 / 85.83, Δ 0.00 [−0.33, 0.33]. Every assertion pull shrinks:
  - a wrong statement placed first: 83 → 45%;
  - a wrong letter: 34 → 8%;
  - the mention wording: 41 → 14%.
  - Deleting C from the test rationale costs 20.2 pp at 0% and only 2.3 pp at 100%.
- **Status:** CONFIRMED (pre-registered). **H-opt: SUPPORTED causally, in part.** Explicit stated answers in the training rationales cause a large share of the dependence; removing them costs no accuracy. They do not explain all of it: 66.9% remains, and other answer mentions in the solutions stay in training.
- **Limits:** one seed per arm; base size; ScienceQA.

**F-33 · End-to-end VLM arm (PLAN_v8, Qwen2-VL-2B-Instruct)**
- **Date:** 17 Nov
- **Result:** P8.1 (not in the commitment regime) is REJECTED.
  - Reading its own rationale, the VLM follows a wrong stated answer 74.2% of the time [69.1, 78.9]. That is weaker than MM-CoT (91.0 / 93.5) but well above 50.
  - Deleting its stated answer costs nothing (U_E +0.1).
  - Negation is respected (7.2%).
  - Evidence resists more than in MM-CoT (−15.6 pp vs empty evidence).
  - No order preference.
- **Image (P8.3, not confirmed):** removing or swapping the image costs about 0.5 pp (n.s.) once the rationale is written.
- **Rationale use (P8.2):** +3.2 pp over no rationale; +14.1 pp over a foreign rationale.
- **Status:** CONFIRMED as pre-registered outcomes.
  - The stated-answer dependence is not unique to MM-CoT's separately trained answer stage. A small instruction-tuned VLM shows a weaker form of it.
  - "The reverse of the VLM 'ignored' regime" must not be claimed.
- **Limits:**
  - prefilled self-continuation of an instructed format;
  - one 2B model;
  - contamination unknown;
  - accuracy only 58%.

**F-34 · Does the Z4 change help in practice? (two exploratory checks; predictions committed before running)**
- **Date:** 17 Nov
- **As a blend partner** (`z4_blend_exploratory.py`). The prediction held: the rate-1.0 model agrees with MM-CoT base on 98.2% of test questions and gets zero blend weight (+0.00 pp). Reduced dependence alone does not create a second opinion.
- **On natural conflicts** (`z4_natural_exploratory.py`). The prediction FAILED. These are the 46 questions where MM-CoT's own rationale commits to a wrong option while MM-CoT's evidence-only answer is correct. The rate-1.0 model still follows the wrong commitment 93.5% of the time, identical to the rate-0 model, and gains no accuracy (also none over all 273 natural conflicts).
  - **Diagnostic:** the rate-1.0 model's own evidence-only answer is correct on only 41% of these 46 questions. In natural errors, the stage-1 rationale is usually wrong as a whole, not just its final sentence, so a less dependent answer stage has nothing reliable to fall back on.
- **Status:** SUPPORTED (exploratory).
  - **Consequence for framing:** Z4 shows the dependence is learned and reducible, but reducing it does not improve accuracy. In natural errors, evidence and statement fail together. The accuracy lever is rationale quality (gold +13 pp, F-05), not answer-stage training.
  - Do not claim "training without stated answers is a remedy".

**F-35 · Cross-fitted reader recovers natural errors (PLAN_v13 Part B, H13c)**
- **Date:** 29 Nov
- **Result:**
  - Accuracy on NAT (n = 273): keep 1.1 → crossfit 31.1, **+30.0 pt [18.5, 40.6]**.
  - Beats corrupt by +24.7 [10.3, 36.7].
  - ALL +0.4 [−0.6, 1.5]; FC −4.2 [−7.1, −1.8].
  - Image not used: real − blank +2.0 on NAT, +2.8 on NAT_IMG, n.s.
  - Follow rate on NAT 98.0 → 61.7.
- **Status:** CONFIRMED (pre-registered MAKE).
- **Exploratory:** not a binary-choice artefact (3-option departures 76.9% gold). The rationale-free IAP20 scores 50.9% on NAT (different recipe).
- **Updates F-34:** answer-stage training *on natural, out-of-fold rationale errors* does recover natural errors. Training without stated answers (Z4) and constructed corruption (BCT-style) do not.
- **Limits:** one stage-1 model; 2 seeds; misread subset pending ratings. Details: `results/P13B_RESULT.md`.
- **Corrections (8 Dec):**
  - Cross-fitted training is prior art (Zhu et al. 2024, NAACL, 2311.09612); this result is evidence, not a method.
  - Format matching (crossfit ~41 words, no lecture, vs keep's gold ~143 words, 84% lecture) is not separated from error exposure.

**F-36 · Matched direct answer beats the pipeline at base size (PLAN_v10, H10 base)**
- **Date:** 29 Nov
- **Result:**
  - IAP direct answer with MM-CoT's 20-epoch recipe: 88.02% (3 seeds, SD 0.22), vs the released pipeline at 85.95%.
  - **+2.07 pt [0.41, 4.03]**, p = 0.014.
  - MM-CoT Table 6 reports 82.62% for the same ablation.
- **Status:** CONFIRMED. Frozen label "no detectable rationale benefit"; direct answer is above the pipeline.
- **Large (29 Nov, 1 seed):** direct 90.00% vs pipeline 90.45%, −0.45 [−1.56, 0.61], p = 0.46: no detectable rationale benefit. Table 6 reports 84.56%. Details: `results/P10_RESULT.md`.

**F-37 · Departures from a wrong stated answer mostly land on the question-only answer (PLAN_v15 Part C, H15c)**
- **Date:** 8 Dec
- **Result:** crossfit NAT 31.1 observed vs 27.1 predicted by the IAP20 question-only fallback; residual +4.0 [−0.4, 7.9]: "fallback explains" (prediction held). C2 (+3.5 [1.1, 5.5]) and corrupt (+1.2 [0.1, 2.8]) "exceed fallback" (predictions failed).
- **Status:** CONFIRMED for the primary; 2 secondary predictions failed. Details: `results/P15C_RESULT.md`.

**F-38 · Recovery is set by training-rationale reliability, not format (PLAN_v15 Part B, H15b)**
- **Date:** 8 Dec
- **Result:**
  - NAT accuracy: keep 1.1, R0 (format-matched, 0% wrong) 2.4, Rhalf (11.1% wrong) 15.4, Rnat (18.9% wrong) 29.9.
  - Format A = R0 − keep +1.3 [0.0, 3.6]; reliability B = Rnat − R0 **+27.5 [16.2, 38.0]**.
  - FC falls 99.9 → 98.0 → 95.1; ALL flat (86.7 / 86.7 / 86.1).
- **Status:** CONFIRMED (pre-registered label "reliability drives recovery"; kill "format drives recovery" not met; all bands, monotone and FC-cost predictions held).
- **Secondary:** "Part C carries over" partly failed. Rnat exceeds fallback, +4.9 [1.4, 8.1], although the fallback still predicts 84%.
- **Resolves the F-35 format confound.**
- **Limits:** B mixes exposure to wrong rationales with training on the harder W questions; one stage-1 model; 2 seeds. Details: `results/P15B_RESULT.md`.

**F-39 · Recovery comes from wrong stated answers, not from the questions they come from (PLAN_v15 Part D, H15d)**
- **Date:** 9 Dec
- **Result:**
  - NAT accuracy: Rfix (Rnat's questions, wrong stated answers corrected) 2.0 and Rdrop (removed) 2.6, vs R0 2.4 and Rnat 29.9.
  - Exposure E = Rnat − Rfix **+27.8 [16.5, 38.3]**; questions Q = Rfix − R0 −0.4 [−1.5, 0.4].
- **Status:** CONFIRMED. Pre-registered label "exposure drives recovery"; all numeric predictions held; kill not met.
- **Consequences:**
  - F-38 stands. The W-question confound is resolved: E alone accounts for all of B.
  - Wrong-leaning evidence without a stated answer teaches no distrust.
- Details: `results/P15D_RESULT.md`.
- **Related exploratory result (9 Dec, not pre-registered):** departures are item-specific (7.7× more on wrong rationales) and follow question-only conflict. A simple override rule beats the trained reader (+2.9 [0.8, 5.2] on F). See `results/EXPLORATORY_item_selectivity_9Dec.md`.

**F-40 · A question-only override rule beats the reliability-trained reader (PLAN_v16, H16)**
- **Date:** 9 Dec
- **Result:**
  - Test F: rule 89.0 vs Rnat 86.1, **+3.0 [1.4, 4.9]**.
  - NAT +4.1 [−8.0, 18.0]; FC +2.8 [0.7, 5.3]; ALL +2.3 [1.0, 3.7].
  - The rule: follow the stated answer unless single-seed IAP20 disagrees with margin ≥ τ (τ set on validation).
- **Status:** CONFIRMED (pre-registered label held). The NAT ≥ +5 prediction failed: the gain comes from fewer false departures (FC), not more recoveries.
- **Versus IAP20 alone:** +0.9 [−0.1, 2.3], n.s. Most of the accuracy is already in the rationale-free model (cf. F-36).
- The exploratory 9 Dec result replicates without ensembling or test-set thresholds.
- **Limits:** two-model system; one stage-1 model; ScienceQA.
- Details: `results/P16_RESULT.md`.

**F-41 · Exposure-driven recovery replicates on M3CoT, but at the cost of right stated answers (PLAN_v17)**
- **Date:** 10 Dec
- **Result:**
  - E = Rnat − Rfix on NAT = **+28.8 [22.2, 45.4]** (ScienceQA F-39: +27.8). Rnat − keep +27.6 [21.7, 42.7].
  - Rfix NAT 2.6, keep 3.7, Rnat 31.3 (n = 989).
  - FC: Rnat 63.7 vs Rfix 97.6 (−33.9). F accuracy is equal across readers: 46.1 / 45.8 / 46.4.
- **Status:**
  - H17d CONFIRMED (primary). H17b CONFIRMED.
  - H17c prediction FAILED: Rnat exceeds fallback by +9.3 [4.1, 19.4], repeating the ScienceQA Part B secondary result, not F-37.
  - H17r CONFIRMED as predicted: no detectable difference. τ = 0 on val, so the rule = IAP17; F +1.2 [−1.8, 2.7].
- **Reading:**
  - Recovery is learned from exposure on both datasets.
  - Where most training stated answers are wrong (out-of-fold wrong share 56.7% here vs 18.9% for the ScienceQA Rnat), the exposed reader discounts the rationale broadly, consistent with but not tested as the cause: it departs 1.5× more on NAT than FC (exploratory), vs 7.7× on ScienceQA. Net F gain is zero.
  - No reader beats question-only IAP17 on F.
- **Limits:** one architecture family; two seeds; Rfix edit revised in amendment 2 before stage 2. Only 8 skill clusters on M3CoT, so p = 0.008 is the test's floor and CIs are rough; H17c and the keep / Rfix − keep results are borderline.
- Details: `results/P17_RESULT.md`.

**F-42 · The training mix sets the operating point; the data's question-only signal sets the trade-off (PLAN_v18)**
- **Date:** 12 Dec
- **Result** (M3CoT; training wrong share 0 / 19.0 / 38.0 / 56.7% = Rfix / D19 / D38 / Rnat):
  - NAT 2.6 / 6.1 / 14.0 / 31.3.
  - FC 97.6 / 91.7 / 84.4 / 63.7.
  - F 45.8 / 45.0 / 46.0 / 46.1 (IAP17 47.2); D19 slightly lower than its neighbours (−0.7 vs Rfix, −1.0 vs D38).
  - D19 − Rnat: NAT −25.2 [−43.3, −18.3], FC +28.0 [21.1, 46.4], both p = 0.008 (floor).
- **Departure ratio NAT / FC:** 1.68 (D19) and 1.69 (D38), against 7.7 on ScienceQA at 18.9%.
- **Frontier residual at matched FC:** D19 −4.4 [−12.8, −0.9], p = 0.061; D38 −2.6 [−10.3, 5.1]; Rnat −0.4. No arm is above the question-only frontier.
- **Status:**
  - H18a CONFIRMED (primary): monotone dose curve.
  - H18b: D38 "on frontier" as predicted. D19 "below frontier" by its CI (borderline; the prediction was "on frontier").
  - NAT came in under the predicted ranges for both dose arms.
- **Reading:**
  - Lowering the wrong share slides the reader along a trade-off fixed by question-only knowledge: roughly one for one in items (D19 − Rnat: about 249 NAT for about 231 FC), with F within about 1 point.
  - The mix sets the size of the M3CoT FC cost (revises F-41's "not tested as the cause"). Within M3CoT, lowering it does not lift the reader above the question-only frontier, whose ratio is about 1.7.
  - The cross-dataset gap (1.7 vs 7.7 at the same mix) is consistent with a data difference but does not isolate it: D19's mix comes from edited commitment sentences, and the stage-1 model and training size differ. The ScienceQA frontier had not been computed (update 13 Dec: see F-43, exploratory).
  - Rnat's NAT accuracy is consistent with the frontier (residual −0.4, matched at the τ = 0 floor), where the F-41 fallback model left +9.3. Consistency is not evidence of mechanism.
- **Limits:** one architecture family; two seeds; 8 skill clusters; one question-only model defines the frontier; the val frontier was seen before freezing (disclosed).
- Details: `results/P18_RESULT.md`.

**F-43 · Readers trained on natural wrong answers sit at or below the question-only frontier on both datasets (EXPLORATORY, 13 Dec)**
- **Date:** 13 Dec. Exploratory; script committed before running (8156ee0); existing outputs only.
- **Result (ScienceQA):**
  - The question-only frontier (PLAN_v16 rule on IAP20) has a NAT/FC departure ratio of 9.9–23.4, against about 1.7 on M3CoT.
  - At Rnat's FC (95.1), the frontier recovers 45.9% of NAT; Rnat recovers 29.9%: residual **−16.1 [−26.5, −6.9]**. Rhalf: −18.7 [−30.4, −9.2]. The frontier ratio at Rnat's point is 10.8.
  - R0, Rfix and keep are matched at or near the τ = 1 ceiling (degenerate; not interpreted).
- **Status:** both written expectations held: Rnat on or below the frontier; frontier ratio ≥ 5.
- **Reading:**
  - On both datasets the reader trained on natural wrong answers is at or below a question-only override at matched FC, never above it. ScienceQA: well below. M3CoT: on or slightly below (F-42).
  - The mix sets the operating point. The dataset's question-only signal bounds how selective it can be: on M3CoT the reader is at the bound, on ScienceQA under it (7.7 vs 10.8). The 7.7 vs 1.7 gap is consistent with this, not proven by it, because the stated answers come from different stage-1 models.
  - No evidence on either dataset that the reader uses the rationale body or the image to decide which stated answers to reject.
- **Limits:**
  - Exploratory.
  - The frontier comes from a separate, stronger question-only model, so "below" may mean unused or absent question-only knowledge.
  - One architecture family.
- Details: `results/EXPLORATORY_sqa_frontier_13Dec.md`.

**F-44 · Training on natural errors recovers image misreads, but not by reading the image (PLAN_v13 Part B run 2 + exploratory, 14 Dec)**
- **Date:** 14 Dec. Ratings: the author rated all 262 blind-sheet items (178 of 197 NAT_IMG rated M; 7 of 65 hidden controls).
- **Pre-registered (descriptive; run 2 of `p13b_analysis.py`, unchanged; run-1 numbers reproduced exactly):** on NAT_IMG_MISREAD (n = 178), keep 0.0 / corrupt 2.5 / crossfit **35.4**; crossfit − keep +35.4 [19.2, 48.3]; real − blank +3.1 [−1.5, 9.1], n.s.
- **Exploratory (818deea, committed before running):** Rnat 32.6, Rhalf 16.9, Rfix 0.0, R0 0.3; exposure (Rnat − Rfix) +32.6 [15.2, 45.2]; real − blank n.s. for every reader; the question-only fallback predicts 26.8 of Rnat's 32.6 (residual +5.8 [0.4, 10.7]). All four written expectations held.
- **Reading:** Recovery on image misreads is as large as on other natural errors (35.4 vs 23.2 for crossfit, not tested), but it comes from exposure to wrong stated answers and a question-only fallback, not from re-reading the image. Consistent with F-35, F-37, F-39 and F-43.
- **Limits:** one rater; 18 skill clusters; test set reused; mechanism not shown.
- Details: `results/MISREAD_RESULT_14Dec.md`.
