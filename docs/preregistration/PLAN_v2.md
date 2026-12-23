# PLAN v2: Rationale uncertainty and selective trust in Multimodal-CoT (pre-registration)

**Written 2026-11-14, before any result from the experiments below exists.** Builds on the completed study (`REPORT.md`).

## Question
Can label-free uncertainty across sampled rationales tell a two-stage multimodal reasoner, per question, whether to use the rationale-trusting answer model (released stage 2, "B") or the rationale-sceptical one (C2, "T")? How much of the measured two-model switching headroom can be recovered?

## Novelty position (checked 2026-11-14)
- **Rationale sampling in MM-CoT is not new.** MC-CoT (arXiv 2311.14109, ECCV 2024) samples rationales via dropout and votes during training. Answer-level self-consistency at inference is Wang et al. (2022). We use sampling as a measurement, and cite both.
- **Gating whether to use CoT is not new.** See Lewis-Lim et al., AACL Findings 2026; arXiv 2510.21007.
- **Our claim is narrower:** a per-question choice between two trained answer policies that differ in rationale trust, an instance-level switching ceiling, cross-fitted label-free gating, and the question of whether rationale reliability is observable at all.

## Fixed facts (from the completed study; seed 0)
- B = 85.95%, T = C2 = 85.85% on test.
- They disagree on 202 questions (B-only right 103, T-only right 99).
- Two-model switching ceiling = 85.95 + 99/4241 = **88.28%**.
- Text-pattern signals ("which option the rationale names") do not separate the disagreements (about 50/50).

## Design
- **Splits.**
  - Train: untouched.
  - Validation is split into V_A / V_B, stratified by subject, seed 0.
  - Test is used once, for final scoring only.
- **Cross-fitting.**
  - C2_A is trained on V_A with released stage-1 validation rationales: 2 epochs, the same hyperparameters as C2.
  - The gate for test is fitted on V_B, using B and C2_A predictions, which are out-of-sample there.
  - Test is scored with B and C2_A. The same is then done with roles swapped (C2_B, gate fitted on V_A). We report both runs and their mean.
- **Sampling.**
  - K = 3 rationales per question from the released stage-1 model, by ancestral sampling, plus the released greedy rationale.
  - **Temperature rule (fixed now):** on 200 validation questions, use T = 1.0 if the mean per-sample stage-2 accuracy is within 5 pp of greedy; otherwise use T = 0.7.
  - Diversity is reported as: the share of questions with all K samples identical, and the number of distinct implied answers.
  - **Precondition:** if more than 90% of questions have K identical samples, Q1 and Q2 are reported as "distribution too concentrated" and the gate is not run.
- **Instrument checks.**
  - Greedy stage-1 regeneration must match the released rationales on a sample.
  - Option-scoring argmax must match the released decoded answers (≥ 99%).
- **Option scoring.** p(option | input) = softmax over options of the summed log-probability of "The answer is (X).", by teacher forcing.

## Hypotheses and decision rules

| ID | Statement | Test | Decision |
|---|---|---|---|
| Q1 | The Monte Carlo rationale marginal (mean of B's option probabilities over greedy + K samples) differs from greedy B | Paired McNemar, bootstrap CI | Report the result whatever its direction |
| Q2 (go/no-go) | Label-free signals predict "T right" vs "B right" on held-out disagreement questions | AUROC of a logistic model, fitted on validation and evaluated on test disagreements | AUROC ≥ 0.60 → run the gate; < 0.60 → report the negative result and skip Q3 |
| Q3 | The gate beats B and the best fixed policy | Paired McNemar, Holm across Q1/Q3/Q4 | Supported only if Holm p < 0.05 **and** the CI excludes 0; headline = ceiling recovery with CI |
| Q4 | Sample agreement is a better abstention signal than B's single-pass confidence | AURC and ECE, bootstrap CI | Supported if the CI on the AURC difference excludes 0 |

**Label-free signals:**
- agreement of the K samples' B-answers with greedy B
- entropy of the marginal
- B and T top-probability and margin
- KL divergence between B and T
- stage-1 mean token log-probability of the greedy rationale

**Best fixed policy:**
- pick the mixture weight α in p = α·p_B + (1−α)·p_T on V_B (or V_A)
- grid 0, 0.05, …, 1

**Gate:**
- (i) a threshold on the single best signal, then (ii) a logistic regression on all signals
- choose T when the predicted P(T better) > 0.5
- fitted only on validation disagreement questions

## Secondary (exploratory, uncorrected)
- The K = 1/2/3 curve.
- Corruption stress tests on test (swap the rationale's named option for another option; shuffle its words; truncate to the first half; use another question's rationale): how often B and T follow the corrupted rationale.
- Large-model replication of the completed study's key findings: lecture null, rationale dependence, image use.

## Reporting rules
- Use the phrases "behavioural dependence on the rationale", "Monte Carlo approximation" and "two-model switching ceiling".
- Report every outcome, whatever its direction.
- Any departure from this plan is listed as a deviation, with its reason.
