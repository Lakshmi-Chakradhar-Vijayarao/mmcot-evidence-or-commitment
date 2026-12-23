# PLAN v4: An independent answer path (Phase 7), pre-registration

**Written 2026-11-15, before any run of the experiments below.** This follows the decision rule in `PLAN_v3.md`. Part III found U_E = −20.4 pp (base) and −17.5 pp (large), below −10 pp, so the rule selects an **independent answer path** over answer-masked training.

## Motivation
- **Part III:** the MM-CoT answer stage follows the rationale's commitment sentence. A wrong stated option is followed 91% (base) and 93.5% (large) of the time, even when the evidence before it is correct.
- **Part II:** a gate between two answer models failed (AUROC 0.52). Both models read the rationale, so when it is wrong neither has another route to the right answer.
- **Question:** does a path that *never reads a rationale* make errors independent enough to repair or flag the commitment regime?

## The system: IAP (independent answer path)
- **Architecture:** identical to the MM-CoT answer stage: T5 with frozen ViT features (145 × 1024) and the gated cross-attention fusion, built from the official repo's `T5ForMultimodalGeneration`.
- **Initialisation:** `declare-lab/flan-alpaca-base`, the same starting point as the paper. The fusion layers are newly initialised. No MM-CoT weights are used.
- **Input:** the official stage-2 prompt with an empty rationale: `Question: … Context: … Options: … Answer:`, built by the official `build_train_pair` with `curr_le_data=""`.
- **Target:** `The answer is (X).`
- **Training:**
  - ScienceQA train split (12,726 questions), seed 0.
  - AdamW at lr 5e-5, weight decay 0.01, batch 8, linear decay, gradient clipping at 1.0, fp32.
  - 10 epochs.
- **Checkpoint selection:** after epochs 2, 4, 6, 8 and 10, measure validation accuracy (option scoring). Keep the best. The test set is not touched until training ends.
- **Scoring:** option probabilities by teacher-forced log p("The answer is (X).") followed by a softmax over the options. This is the same scorer as in Part III, where it matched the released predictions on 100% of questions.

## Reference systems
- **MM-CoT base:** the released answer model, reading the released stage-1 rationales (validation and test) in the official `Solution: …` format, scored the same way.
- **Instrument check:** its argmax must match the released test predictions on ≥ 99.5% of questions.
- **MM-CoT large (secondary):** the same, with the large rationale and answer models.

## Hypotheses (directional, written before data)
- **H7.1 (independence).** On test questions whose rationale names only a wrong option (the Part I stratum, n = 322 for base), IAP accuracy is ≥ 50%. MM-CoT base scores 20.8% there.
- **H7.2 (complementarity).** The oracle accuracy (IAP or MM-CoT correct) is ≥ MM-CoT accuracy + 5 pp on test.
- **H7.3 (primary: combination).**
  - Policy: p_mix ∝ p_MM^(1−w) · p_IAP^w.
  - w is chosen on the validation split from {0, 0.1, …, 1} by accuracy; ties go to the smaller w (closer to MM-CoT).
  - Prediction: test accuracy of p_mix exceeds MM-CoT base, with an exact McNemar p < 0.05 and a paired-bootstrap 95% CI (10,000 resamples) that excludes 0.
- **H7.4 (selective prediction, secondary).**
  - Questions are ranked by the max probability of p_mix.
  - Prediction: at 80% coverage, accuracy ≥ 93.0% (Part II's best signal, which needs three stage-1 samples per question). AURC is reported against Part II's 0.079.
  - The agreement rule (answer only when the argmaxes of IAP and MM-CoT agree) is reported with its coverage and accuracy.

## Reported regardless of outcome
- IAP validation accuracy per checkpoint, and IAP test accuracy.
- H7.1–H7.4 broken down by the Part III factorial set F (rationales with an explicit commitment) vs the rest.
- Secondary: the same mix with MM-CoT large (w re-chosen on validation).
- Holm correction across H7.1–H7.3. H7.1 uses a one-sided binomial test against 50%. H7.2 is descriptive: oracle accuracy and its bootstrap CI.

## Decision
- **H7.3 passes:** the method contribution is "a rationale-independent path repairs the commitment regime". The paper is written around Part III → Phase 7.
- **H7.3 fails, H7.4 passes:** the contribution is a cheap selective-prediction signal (one extra forward pass instead of three stage-1 samples).
- **Both fail:** reported as a negative result. The commitment regime is then not fixable by late fusion at this scale.

## Known limitations (stated in advance)
- One training seed (a second only if time allows).
- w and the checkpoint are both chosen on the validation split, so the test set is used once.
- The IAP is a direct-answer model; whether it is "independent" of the rationale is tested (H7.1), not assumed.

## Outcome (recorded 2026-11-15, after the run)
- **Instrument checks:** 1.0 for base and large.
- **IAP training:** validation accuracy 80.12 / 82.48 / 84.44 / 85.31 / 85.36 at epochs 2–10; best = epoch 10. IAP test accuracy 86.98%.
- **H7.1: not confirmed.** 53.4% on the wrong-only stratum (n = 322), one-sided binomial p = 0.12 vs 50% (Holm 0.12). MM-CoT scores 20.8% there.
- **H7.2: confirmed.** Oracle 92.78%, +6.84 pp [6.11, 7.59].
- **H7.3: confirmed (primary).** w = 0.7, blend 88.09% vs 85.95%, +2.15 pp [1.56, 2.74], McNemar Holm p = 2.4×10⁻¹².
- **H7.4: confirmed.**
  - 95.43% at 80% coverage (AURC 0.026).
  - Ranking-only check (MM-CoT answers, blend confidence): 95.20%, AURC 0.027.
- **Large secondary:**
  - blend +0.24 pp, Holm p = 0.062, not significant;
  - oracle +3.80 pp, below the 5 pp bar;
  - 96.4% at 80% coverage;
  - H7.1 is not applicable (base stratum).
- **Decision:** H7.3 passes, so the contribution is a rationale-independent second answer path.
- **Exploratory, not pre-registered:**
  - **IAP vs MM-CoT:** +1.04 pp, p = 0.063 (a tie).
  - **Blend control:** with a rationale-reading C2 model, +0.05 / 0.00 pp.
  - **Near-duplicate split:** IAP is worse on near-duplicates.
- **Analysis fix:** the script's pass flags first checked point estimates only; they now apply the plan's Holm-corrected tests. This changed H7.1 from "pass" to "not confirmed", and the large H7.3 likewise.
- Full results: `REPORT.md` Part IV and `results/iap_results.json`.
