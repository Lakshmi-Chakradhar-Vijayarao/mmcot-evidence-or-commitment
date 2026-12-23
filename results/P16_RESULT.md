# PLAN_v16 result: question-only override rule vs the reliability-trained reader (run once, 2026-12-09; `results/p16_results.json`)

- Script `p16_analysis.py` = frozen (866beff). Run once on test; stdout in `results/p16_run_stdout.txt`.
- No GPU: existing IAP20 (s0–s2), Rnat (s0, s1) and keep outputs; released MM-CoT val/test rationales.
- τ chosen on validation only: 0.7, 0.95, 0.95 for the three IAP20 seeds.
- Each rule uses one IAP20 seed. Accuracy is averaged over the three rules; no voting.

## Accuracy on test (%)

| System | F (n = 1,965) | NAT (273) | FC (1,692) | ALL (4,241) |
|---|---|---|---|---|
| keep (MM-CoT reader, gold-trained) | 86.1 | 1.1 | 99.8 | 85.9 |
| Rnat (reliability-trained reader) | 86.1 | 29.9 | 95.1 | 86.1 |
| IAP20 alone (no rationale) | 88.1 | 50.9 | 94.1 | — |
| **override rule** | **89.0** | **33.9** | **97.9** | **88.4** |

The rule overrides the stated answer on 35.9% of NAT and 2.1% of FC (6.8% of F).

## Contrasts (Δ pt [95% skill-clustered CI], cluster-permutation p)

| Contrast | F | NAT | FC |
|---|---|---|---|
| **rule − Rnat** (primary: F) | **+3.0 [1.4, 4.9]**, p < 0.001 | +4.1 [−8.0, 18.0], p = 0.56 | +2.8 [0.7, 5.3], p = 0.015 |
| rule − IAP20 alone | +0.9 [−0.1, 2.3], p = 0.18 | −17.0 [−24.0, −9.2] | +3.8 [1.6, 6.7] |
| rule − keep | +2.9 [0.7, 6.1] | +32.8 [18.5, 51.2] | −1.9 [−2.9, −1.1] |

Across ALL test questions (non-F answered by IAP20), the rule minus Rnat is +2.3 [1.0, 3.7].

## Against the committed predictions

| Prediction | Committed | Observed | |
|---|---|---|---|
| Label | "rule beats trained reader" | "rule beats trained reader" | **held**; kill not met |
| rule − Rnat on F | +1 to +4 | +3.0 | ✓ |
| rule − Rnat on NAT | ≥ +5 | +4.1, CI includes 0 | **✗ failed** |
| rule − Rnat on FC | > −1.5 | +2.8 | ✓ |
| rule − IAP20 on F | positive point estimate | +0.9 | ✓ (CI includes 0) |

The exploratory 9 Dec advantage (+2.9) **survives** with a single seed and τ chosen on validation (+3.0). It was not an artefact of ensembling or of choosing the threshold on test.

## Reading
1. **The rule wins by departing more carefully, not by recovering more errors.**
   - It and Rnat recover similar shares of natural errors (33.9 vs 29.9; n.s.).
   - The rule keeps far more correct stated answers (FC 97.9 vs 95.1).
   - This is a correction to the prediction: I expected the gain on NAT; it is on FC.
2. **The trained reader is a poorer user of the conflict signal than a fixed threshold on it.** Rnat departs on 4.9% of FC, the rule on 2.1%, for slightly fewer recoveries. Training on unreliable rationales lowers the reader's bar for acting on conflict without making it more precise.
3. **Over the rationale-free model alone, the gain is small and not significant** (+0.9 [−0.1, 2.3] on F). This fits F-36: at base size, MM-CoT's rationale adds little or nothing over a matched direct answer. The rule's value over IAP20 is a trade:
   - it keeps more correct stated answers (FC +3.8);
   - it loses natural errors that IAP20 alone would get right (NAT −17.0).
4. **Practical meaning.** When a rationale-free model is available, a two-line rule outperforms training the answer stage on natural rationale errors (+3.0 on F, +2.3 on all of test). But most of the accuracy is already in the rationale-free model.

## Limits
- Two models (IAP20 + rationale) vs one; not equal compute.
- One stage-1 model; ScienceQA; Rnat has 2 seeds.
- The NAT contrast is wide ([−8.0, 18.0]), so the "similar recovery" reading is weak.
