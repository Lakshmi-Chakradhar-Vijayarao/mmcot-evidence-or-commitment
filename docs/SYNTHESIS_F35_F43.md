# How a two-stage MM-CoT reader learns to override wrong stated answers, and what limits it (F-35 to F-43)

Consolidated 13 Dec 2026 from the findings register. Every number below is copied from the register entry and result file named with it, except the Phan et al. figures, which come from `~/Desktop/credence-ai/research/empirical_discovery/CONTRADICTORY_FINDINGS_REGISTER.md`. Pre-registered results and exploratory results are marked as such.

## Summary
- In MM-CoT, the answer stage almost always follows the option its own rationale states, including when that option is wrong (keep: 1.1% correct on natural errors, ScienceQA).
- Training the answer stage on out-of-fold rationales that sometimes state a wrong answer teaches it to override them (+30.0 on natural errors). That recovery comes from exposure to wrong stated answers, not from format or from the questions they come from. It replicates on M3CoT.
- What the reader does is consistent with a question-only override, though the mechanism is not shown:
  - its departures follow question-only disagreement (F-37);
  - the share of wrong stated answers in training sets how often it departs (F-38, F-42);
  - how well question-only knowledge separates wrong stated answers from right ones bounds how selective those departures can be. On M3CoT the reader is at that bound; on ScienceQA it is well under it.
- The trained reader sits at or below the trade-off that a separate question-only model plus a threshold achieves, and never above it. This is pre-registered on M3CoT (F-42) and **exploratory** on ScienceQA (F-43).
- There is no evidence on either dataset that it uses the rationale body or the image to decide which stated answers to reject.

## The chain of evidence

| # | Claim | Evidence | Status | Source |
|---|---|---|---|---|
| F-35 | Training on natural out-of-fold rationale errors recovers natural errors | NAT 1.1 → 31.1, +30.0 [18.5, 40.6]; FC −4.2; image not used (real − blank +2.0, n.s.) | Pre-registered, confirmed | `P13B_RESULT.md` |
| F-36 | At base size the rationale adds nothing over a matched direct answer | Direct 88.02 vs pipeline 85.95, +2.07 [0.41, 4.03] (paper's ablation: 82.62) | Pre-registered, confirmed | `P10_RESULT.md` |
| F-37 | Departures from a wrong stated answer mostly land on the question-only answer | Observed 31.1 vs fallback-predicted 27.1, residual +4.0 [−0.4, 7.9] | Pre-registered, confirmed (2 secondary predictions failed) | `P15C_RESULT.md` |
| F-38 | Recovery is set by training-rationale reliability, not format | R0 2.4 / Rhalf 15.4 / Rnat 29.9 at 0 / 11.1 / 18.9% wrong; format effect +1.3 [0.0, 3.6] | Pre-registered, confirmed | `P15B_RESULT.md` |
| F-39 | Recovery comes from the wrong stated answers themselves | E = Rnat − Rfix +27.8 [16.5, 38.3]; questions effect −0.4 [−1.5, 0.4] | Pre-registered, confirmed | `P15D_RESULT.md` |
| F-40 | A question-only override rule beats the trained reader | F: rule 89.0 vs Rnat 86.1, +3.0 [1.4, 4.9]; gain from fewer false departures (FC +2.8) | Pre-registered, confirmed (NAT prediction failed) | `P16_RESULT.md` |
| F-41 | Exposure effect replicates on M3CoT, but at the cost of right stated answers | E +28.8 [22.2, 45.4]; FC Rnat 63.7 vs Rfix 97.6; F equal (~46); no reader beats IAP17 (47.2) | Pre-registered, confirmed (H17c failed) | `P17_RESULT.md` |
| F-42 | The training mix sets the operating point on M3CoT; the reader stays on or below the question-only frontier | 0 / 19 / 38 / 56.7% wrong: NAT 2.6 / 6.1 / 14.0 / 31.3, FC 97.6 / 91.7 / 84.4 / 63.7; frontier residual D19 −4.4 [−12.8, −0.9] (p = 0.061), D38 −2.6 | Pre-registered, H18a confirmed; H18b half held | `P18_RESULT.md` |
| F-43 | ScienceQA's frontier is far more selective, and its reader sits well below it | Frontier ratio 9.9–23.4 (M3CoT about 1.7); Rnat residual −16.1 [−26.5, −6.9] | **Exploratory** | `EXPLORATORY_sqa_frontier_13Dec.md` |
| F-44 | Image misreads are recovered, but not by reading the image | Misread NAT (n 178, author-rated): keep 0.0 → crossfit 35.4, +35.4 [19.2, 48.3]; real − blank +3.1 n.s.; Rnat − Rfix +32.6 [15.2, 45.2] | Pre-registered (descriptive) + exploratory | `MISREAD_RESULT_14Dec.md` |

## What the chain supports
1. **Recovery is learned from exposure.**
   - Readers never shown a wrong stated answer follow it almost always (Rfix NAT 2.0 on ScienceQA, 2.6 on M3CoT).
   - Readers shown natural wrong stated answers in training recover about 30% of natural errors, on two datasets.
2. **The mix sets the operating point.**
   - On both datasets, recovery rises and accuracy on right stated answers falls monotonically with the training wrong share (F-38 at 0 / 11 / 19%; F-42 at 0 / 19 / 38 / 57%).
   - Overall accuracy on items with a stated answer barely moves (ScienceQA F 86.4 / 86.5 / 86.1 for R0 / Rhalf / Rnat, from F-43; M3CoT F 45.0–46.1).
3. **The data's question-only signal bounds the trade-off.**
   - A question-only override is about 10–23 times as likely to depart on wrong stated answers as on right ones on ScienceQA, and about 1.7 times on M3CoT (F-42; ScienceQA exploratory, F-43).
   - The trained readers' own ratios (7.7 vs about 1.7) follow the same order. On ScienceQA the reader stays under its frontier (7.7 vs 10.8 at the matched point), so the frontier is a ceiling, not what determines its selectivity.
   - Which stated answers are wrong also differs by dataset (different stage-1 models), so the cross-dataset comparison is consistent with, not proof of, a signal difference.
4. **The trained reader shows no gain beyond question-only knowledge.**
   - On M3CoT it sits on or slightly below the question-only frontier at every dose.
   - On ScienceQA it is well below it (−16.1), and a simple override rule beats it on F (+3.0, F-40).

## What it does not show
- **That the reader uses the image or the rationale body.** ScienceQA: real − blank +2.0 on NAT, n.s. (F-35), and +3.1 n.s. on the 178 rated image misreads (F-44). M3CoT: Rnat NAT 28.4 with blank image features vs 31.3 with real ones (no CI computed for this difference), and its fallback residual is unchanged, +9.0 blank vs +9.3 real (`P17_RESULT.md`). No arm is above the frontier.
- **Why ScienceQA's reader falls below a question-only model.** It may have the knowledge and not use it, or lack it. Matching against a separately trained question-only model cannot separate the two (F-43 limits).
- **A cross-dataset causal claim about the signal.** F-42's D19 reaches its 19% by editing commitment sentences, whereas ScienceQA's 18.9% is natural. The stage-1 models and training sizes differ. F-43 supports the reading but is exploratory.
- **Generality beyond this architecture.** One family (FLAN-Alpaca-base with ViT features), base size, two seeds per arm. M3CoT has only 8 skill clusters (p floor 0.008).

## Relation to prior work (as recorded; see the notes on each)
- **Cross-fitted (out-of-sample) rationale training is prior art:** Zhu et al. 2024, NAACL, 2311.09612 (F-35 correction). These results are evidence about what it teaches, not a new method.
- **Constructed-conflict training (BCT-style corrupt arm) barely transfers to natural errors** in this pipeline (follow rate 94.1 → 11.6 on constructed conflicts vs 98.0 → 92.5 on natural errors; `P13A_RESULT.md`).
  - The general gap between injected and natural errors is already reported for LLM self-recovery by Phan et al., arXiv 2603.16331: natural-error recovery, computed from their Table 1 conditional on wrong thinking, is about 0–11%, against 41–82% for injected errors.
  - The gap here is a supporting replication in a different setting (a trained answer stage), not a new claim.
- **Direct answer matching or beating CoT at this scale** agrees with Sprague et al. 2025 (F-36 direction; noted in the anomaly register).
- **Other related work listed in the repo but not re-read for this summary:** BCT (Chua, 2403.05518), SCOTT, Lee 2607.14552, Welch 2603.16728.
  - Whether BCT-style evaluations were ever scored on natural reasoning errors has not been checked in full text.

## Open items
- **Human labels for the 46 NAT_EG items:** optional. They would replace the model-judged "evidence alone gives gold" label of P13A.
- **The open mechanism question:** whether a reader can be trained to beat the question-only frontier at all, e.g. one given the image without the stated answer. No experiment is planned; anything proposed would need its own gate.
