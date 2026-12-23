# Exploratory (not pre-registered), 9 Dec: are answer-stage departures item-specific?

Data: existing PLAN_v12/13/15-Part-B test outputs and IAP20 base (3 seeds). No Part D outputs used. F = test questions whose released base rationale states exactly one option (n = 1,965); NAT = stated option wrong (273); FC = stated option right (1,692).

## 1. Departures are item-specific, not one global trust level

| Reader | Departs on NAT (%) | Departs on FC (%) | Ratio | NAT: q-only agrees / disagrees | FC: q-only agrees / disagrees | AUROC (departure → stated wrong) |
|---|---|---|---|---|---|---|
| keep | 2.0 | 0.2 | 9.7 | 0.4 / 3.1 | 0.2 / 1.2 | 0.51 |
| R0 | 2.7 | 0.1 | 31.0 | 0.0 / 4.7 | 0.1 / 0.6 | 0.52 |
| Rhalf | 19.0 | 2.0 | 9.3 | 4.0 / 29.5 | 1.3 / 16.5 | 0.60 |
| Rnat | 37.4 | 4.9 | 7.7 | 17.9 / 50.9 | 3.2 / 37.1 | 0.71 |
| crossfit | 38.3 | 4.4 | 8.7 | 15.2 / 54.3 | 2.6 / 38.2 | 0.72 |

- "q-only disagrees" = at least 2 of 3 IAP20 seeds pick a different option from the stated one. It holds on 59.0% of NAT and 5.0% of FC. As a detector of a wrong stated answer, this signal alone has AUROC 0.825.
- Readers trained on reliable rationales hardly depart anywhere. Reliability training mainly raises departures where the question-only answer conflicts with the stated one. The FC cost sits almost entirely in the 5% of FC items with that conflict.
- **Correction to P15B_RESULT.md, Reading 2:** the reader does not learn "a single trust level". It learns *when* to distrust, and the when is mostly conflict with its question-only knowledge. Training reliability sets how readily it acts on that conflict. The trade-off against FC remains.

## 2. A trivial rule beats the trained reader

The rule: follow the stated answer, unless at least 2 of 3 IAP20 seeds disagree; then take the IAP20 majority.

| Set | keep | Rnat | IAP20 alone | rule (≥ 2/3) | rule (3/3) |
|---|---|---|---|---|---|
| NAT | 1.1 | 29.9 | 50.9 | 51.6 | 38.8 |
| FC | 99.8 | 95.1 | 94.1 | 95.0 | 96.6 |
| F | 86.1 | 86.1 | 88.1 | 89.0 | 88.6 |

- Rule (≥ 2/3) minus Rnat on F: +2.9 pt [0.8, 5.2] (skill-clustered).
- **Caveats:**
  - The rule uses a 3-seed IAP20 majority (an ensemble), while Rnat averages 2 seeds.
  - Two thresholds were looked at on test.
  - IAP20 alone is already above the pipeline (F-36).
- **Reading:** the trained reader is a worse detector (AUROC 0.71) than the question-only conflict it mostly relies on (0.825). It recovers fewer natural errors at the same FC cost.

## What this suggests (needs pre-registration before any claim)
- **H-sel:** an answer stage given an explicit question-only-conflict signal recovers natural errors at lower FC cost than reliability-trained readers.
- First test, no GPU:
  - choose the threshold on validation, not test;
  - use single-seed IAP20 to remove the ensemble advantage;
  - compare with Rnat per seed.
