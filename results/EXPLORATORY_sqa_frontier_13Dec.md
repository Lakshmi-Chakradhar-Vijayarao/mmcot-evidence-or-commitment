# Exploratory (not pre-registered), 13 Dec: the question-only frontier on ScienceQA

- **Script:** `p18x_sqa_frontier.py`, committed before running (8156ee0) and run once. Output in `results/p18x_sqa_frontier.json`, stdout in `results/p18x_sqa_frontier_stdout.txt`.
- **Data:** existing test outputs only, no GPU.
  - keep (PLAN_v12); R0, Rhalf, Rnat (PLAN_v15 Part B); Rfix (Part D). Seeds 0 and 1 each.
  - IAP20 base, seeds 0, 1 and 2.
  - The released MM-CoT base test rationales give the stated option K.
- **Sets:** F = 1,965; NAT = 273; FC = 1,692.
- **Method:** as in PLAN_v18. The frontier is the PLAN_v16 rule on IAP20 probabilities, with τ matched per seed to each arm's FC accuracy. The residual is the arm's NAT minus the matched rule's NAT. CIs are skill-clustered.
- **Reproducibility check:** the per-arm departure rates and ratios reproduce `EXPLORATORY_item_selectivity_9Dec.md` exactly (e.g. Rnat 37.4 / 4.9, ratio 7.7).

## Question
On M3CoT, every reader sits on or below a question-only frontier whose departure ratio is about 1.7 (PLAN_v18). Does ScienceQA's Rnat also sit on ScienceQA's own frontier, and is that frontier far more selective?

The expectation was written in the script before running:
- Rnat "on" or "below" the frontier;
- the frontier's ratio at Rnat's matched point ≥ 5.

## ScienceQA question-only frontier (mean of 3 IAP20 seeds)

| τ | Departure NAT | Departure FC | Ratio | NAT acc | FC acc |
|---|---|---|---|---|---|
| 0.0 | 58.5 | 5.9 | 9.9 | 50.9 | 94.1 |
| 0.5 | 44.6 | 3.5 | 12.8 | 39.8 | 96.5 |
| 0.9 | 35.7 | 2.0 | 17.9 | 33.9 | 98.0 |
| 0.99 | 30.9 | 1.3 | 23.4 | 30.5 | 98.7 |

On M3CoT (val) the same rule gives a ratio of 1.6–1.9 at every τ.

## Readers vs the frontier at matched FC

| Arm | Wrong share | NAT | FC | Reader's ratio | Frontier NAT at matched FC | Residual [CI], p | Frontier ratio there | Label |
|---|---|---|---|---|---|---|---|---|
| keep | (gold) | 1.1 | 99.8 | 9.7 | 7.6 | −6.5 [−11.8, −2.1] | 64.0 | (near ceiling, not interpreted) |
| R0 | 0% | 2.4 | 99.9 | 31.0 | 0.0 | +2.4 [0.4, 5.8] | — | (degenerate, see below) |
| Rfix | 0% | 2.0 | 99.9 | 37.2 | 0.0 | +2.0 [0.4, 4.8] | — | (degenerate, see below) |
| Rhalf | 11.1% | 15.4 | 98.0 | 9.3 | 34.1 | **−18.7 [−30.4, −9.2]**, p < 0.001 | 17.3 | below frontier |
| **Rnat** | 18.9% | 29.9 | 95.1 | 7.7 | 45.9 | **−16.1 [−26.5, −6.9]**, p < 0.001 | 10.8 | **below frontier** |

**R0, Rfix and keep:**
- Their FC (99.9) is above anything the rule reaches below τ = 1, so they are matched at τ = 1.0, where the rule never overrides (NAT 0).
- keep is matched at τ = 1.0 / 0.999 / 1.0, the same ceiling, so its −6.5 is not interpreted either.
- The R0 / Rfix "above frontier" label is an artefact of that ceiling: a reader that departs at all on NAT scores above a rule that cannot. It says nothing about selective use and is not interpreted.

## Expectation vs outcome
- **Rnat "on or below":** held, **below** by 16.1 points.
- **Frontier ratio at Rnat's point ≥ 5:** held, 10.8.

## Reading
1. **ScienceQA's question-only frontier is far more selective than M3CoT's.**
   - At Rnat's operating point, question-only departures are 10.8 times as frequent on NAT as on FC, against about 1.7 on M3CoT.
   - The cross-dataset selectivity gap (Rnat 7.7 vs about 1.7) therefore matches a difference in how well question-only knowledge separates wrong stated answers from right ones.
   - This supports the reading PLAN_v18 had to leave as an inference.
2. **On ScienceQA the trained readers are well below the frontier.**
   - At Rnat's FC (95.1), departing on IAP20's confidence would recover 45.9% of NAT; Rnat recovers 29.9%. Rhalf falls short by a similar margin.
   - So the reader trained on natural wrong rationales does not use question-only knowledge as well as a separately trained question-only model plus a threshold. This is the item-level form of F-40, where the val-tuned rule beat Rnat on F by +3.0.
3. **Together with M3CoT:**
   - Readers trained on natural wrong stated answers sit **at or below** the question-only frontier on both datasets, never above it.
   - The training mix sets the operating point (F-38, F-42).
   - The dataset's question-only signal bounds how selective that point can be: about 1.7 on M3CoT, 10–23 on ScienceQA. On M3CoT the reader is at the bound; on ScienceQA it stays under it (ratio 7.7 vs 10.8 at the matched point).
   - Which stated answers are wrong comes from different stage-1 models on the two datasets, so this comparison is consistent with a signal difference but does not isolate it.
   - On neither dataset is there evidence that the reader uses the rationale body or the image to decide which stated answers to reject.

## Limits
- **Exploratory:** not pre-registered as a plan. The expectation was committed in the script before running, but the analysis follows two days of looking at these arms.
- **The frontier uses IAP20, a separately trained direct-answer model** (F accuracy 88.1). The reader's own question-only knowledge may be weaker, so "below frontier" can mean either of two things:
  - the reader has the knowledge but does not use it;
  - the reader lacks the knowledge.
  
  This analysis cannot tell them apart.
- **Matching is on the arm's FC accuracy with a separate model.** At the extremes (R0, Rfix) the match is degenerate.
- **One architecture family, two seeds per arm.**
