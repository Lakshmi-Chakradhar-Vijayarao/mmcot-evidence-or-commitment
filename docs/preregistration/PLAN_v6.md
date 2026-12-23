# PLAN v6 (LOCK-3/4): recipe-matched two-stage control, pre-registration

**Frozen 2026-11-15, 15:15 IST, before any run. Committed to git before execution.**

## Question
Part IV found that a rationale-free model (the IAP) ties the released MM-CoT pipeline, and that blending it with MM-CoT adds 2.15 pp. Two confounds remain:
- **Training recipe:** the IAP used our recipe; the released pipeline used the authors'.
- **Shared weights:** the Part IV control partner (C2) shared MM-CoT's weights.

The RMC ("recipe-matched control") has the IAP's exact recipe, but reads the rationale in the official two-stage format.

## Systems
| Model | Initialisation | Training input | Validation / test input | Seeds |
|---|---|---|---|---|
| RMC | FLAN-Alpaca-base + new fusion | official stage-2 gold format `Solution: {gold lecture} {gold solution}` (`M.build_input(P, q, None)`) | released generated rationales (`Solution: …`) | 0, 1, 2 |
| IAP | same | empty rationale (QCM → A) | empty | 0 (PLAN_v4), 1, 2 |

**Recipe** (identical for all models): 10 epochs, AdamW lr 5e-5, weight decay 0.01, batch 8, linear decay, clipping at 1.0, fp32. The best checkpoint is chosen by validation accuracy at epochs 2, 4, 6, 8 and 10.

**Scoring:** option scoring, as in Parts III–V.

**Deviation from PLAN_v4, stated in advance.** For seeds ≥ 1 the fusion-layer initialisation is seeded (`torch.manual_seed(seed)` before `from_pretrained`). PLAN_v4's IAP seed 0 did not seed it.

**On every RMC model:**
- the Part III profile conditions: ORIG, E_ONLY, C_ONLY, E+T_TEXT, E+T_TEXT_OTHER, E+T_LETTER_OTHER, PERM, FOREIGN_DIFF;
- the PLAN_v5 battery: B_NEG, B_MENTION, B_END_PLAIN, B_CFIRST, B_TWOC_XN, B_TWOC_NX, B_EMPTY_CWRONG;
- the same F and X as Part III / PLAN_v5 (base rationales).

## Frozen code (SHA-256 prefixes)
| File | Hash |
|---|---|
| `phase6.py` | `3ee34ec440748a2f` |
| `rmc_analysis.py` | `630e1fb70ce2c1c5` |
| `build_phase67.py` | `1c04c7abfeaf2cbc` |
| `p6_rmc_s0.ipynb` | `879d4e3fd819d411` |
| `p6_rmc_s1.ipynb` | `86b8185fb71355cf` |
| `p6_rmc_s2.ipynb` | `fb49c559f0d5e064` |
| `p6_iap_s12.ipynb` | `b6c5507186c5c5a7` |
| `battery_analysis.py` | `7607946e703222cc` |
| `iap_analysis.py` | `6122f6c9b864aadc` |

## Gates (applied mechanically by `rmc_analysis.py`)
**G1, does reading the rationale help?** Δ = mean-over-seeds accuracy(RMC) − mean-over-seeds accuracy(IAP), paired per question, on test.

| Result | Label |
|---|---|
| Δ ≥ +1 pp, p < 0.05 and CI > 0 | "rationale helps under the matched recipe" |
| Δ ≤ −1 pp, p < 0.05 and CI < 0 | "rationale hurts" |
| \|Δ\| < 1 pp and p ≥ 0.05 | "no measurable accuracy benefit" |
| otherwise | "inconclusive" |

**G2, why does the blend help?** For each RMC seed, the validation-tuned log-linear blend with MM-CoT base (the PLAN_v4 procedure) minus MM-CoT. Mean over seeds:

| Mean gain | Label |
|---|---|
| ≤ +0.5 pp | "an independent rationale-reading partner is largely redundant" (supports H-F: skipping the rationale is what matters) |
| ≥ +1.5 pp | "independent weights suffice" (rejects H-F) |
| otherwise | "unresolved" |

The IAP-seed blends are reported alongside.

**G3, does the regime come from the training format?** Mean RMC S_C (follow-rate under E + "Therefore, the answer is {X}.").

| Result | Label |
|---|---|
| ≥ 50% | "commitment regime arises from the training format" |
| < 50% | "regime is checkpoint-specific" |

**Exploratory, reported without a gate:**
- the RMC's battery profile: negation and mention pulls, position, R_last (which order rule a retrain learns);
- the RMC vs the released MM-CoT (our recipe vs the authors').

**Statistics (LOCK-2):**
- skill-clustered bootstrap CIs (5,000 resamples);
- paired cluster sign-flip permutation p (10,000 flips);
- Holm across G1 and the per-seed blend tests.

## Stopping and exclusion rules
- **Failed training.** A model whose best validation accuracy is below 75% counts as a failed run. It is reported, and excluded from G1–G3.
- **Incomplete seeds.** If fewer than 3 RMC or IAP seeds complete (time-outs, quota), the analysis runs on those available and every label is marked "provisional (n seeds)".
- **One analysis.** The analysis is run once, after all runs finish. Per-seed accuracies appear in the Kaggle logs, but no interpretation is made until then.

## Prohibited until the gates decide
- "CoT adds nothing."
- "Rationale-independence causes the blend gain."

## Deviations (operational, logged during execution)
1. **2026-11-15 16:00 IST, second Kaggle account.** RMC seeds 1 and 2 run on a second Kaggle account, to use two more GPU sessions. The notebooks are byte-identical to the frozen ones (same SHA-256), the accelerator setting is the same, and so is the public data. There are no changes to code, data or recipe.

## Outcome (analysis run once, 2026-11-16, `results/rmc_results.json`)
All 6 runs completed (3 RMC, 3 IAP seeds); none excluded (best validation 85.26–85.52%).
- **G1: "no measurable accuracy benefit".** RMC 85.83% (all three seeds; predictions differ on about 1.5% of questions between seeds) vs IAP 86.76% ± 0.24. Δ = −0.94 pp, skill CI [−2.87, 0.88], p = 0.354. The RMC is 0.12 pp below the released MM-CoT base.
- **G2: "an independent rationale-reading partner is largely redundant".** RMC blends gain −0.02, 0.00 and 0.00 pp (mean −0.01). IAP blends gain +2.15 [1.07, 3.49], +2.59 [1.29, 4.23] and +2.38 [1.21, 3.92].
- **G3: "commitment regime arises from the training format".** RMC S_C = 92.8 / 95.3 / 90.1 (mean 92.7).
- **Exploratory profile (RMC seeds 0/1/2):**
  - U_E: −20.2 / −21.0 / −18.7;
  - negation pull: −6.0 / −5.9 / −5.1;
  - mention pull: +26.3 / +28.5 / +33.8;
  - position effect: +7.9 / +12.9 / +7.0;
  - R_last: 35.3 / 44.8 / 33.4 (the first of two statements is favoured, as with released base).
- **Wording note.** "Commitment regime" is the frozen label. The project's current term is "stated-answer dependence"; the meaning is the same.
