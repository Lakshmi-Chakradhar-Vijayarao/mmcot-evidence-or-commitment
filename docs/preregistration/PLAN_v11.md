# PLAN v11: is the spine real? Z4 seed replication (A) and a blind human audit of natural conflicts (B)

**Frozen 2026-11-18, before any run or rating. Committed to git before execution.**
PLAN_v10 (the 20-epoch direct-answer model) is **parked**. It answers a secondary question and cannot change the central claim. It stays frozen and may be run later unchanged.

## Why these two
- **The central claim** has two parts:
  1. the answer stage gives the rationale's explicit stated answer disproportionate weight;
  2. this is learned from answer-bearing training rationales (Z4, PLAN_v9).
- **Two weak points:**
  - The Z4 rate-1.0 arm has one seed. The rate-0 arm has three: S_C 92.8 / 95.3 / 90.1.
  - The 46 base + 36 large "natural conflicts" were defined by a model judgement: the answer stage, reading the evidence alone, picks gold. One inspected item (test id 20675) shows that judgement can disagree with a human reading.

## Part A: Z4 rate 1.0, seeds 1 and 2
- **Runs:** `p9b_z4_r10_s1.ipynb`, `p9b_z4_r10_s2.ipynb`. Each is identical to the frozen `p9_z4_r10.ipynb` except the seed passed to the unchanged `phase9.run`.
- **Arms:**
  - rate 0: PLAN_v6 RMC seeds 0, 1, 2 (existing, not re-run);
  - rate 1.0: Z4 seed 0 (PLAN_v9) plus seeds 1 and 2.
- **H11a:**
  - Δ = S_C(rate 1.0) − S_C(rate 0), on the 1,965-question battery set F_b.
  - Per-question following is averaged over the three seeds of each arm.
  - Statistics: skill-clustered bootstrap CI and cluster permutation p.

| Result | Label |
|---|---|
| Δ ≤ −10 pp, CI upper < 0, p < 0.05, **and each new seed's S_C ≤ (rate-0 mean − 10)** | "replicates" |
| mean S_C of the two new seeds > (rate-0 mean − 10) | "does not replicate" |
| otherwise | "partial" |

The per-seed condition stops the discovery seed (seed 0) from carrying the result.

- **Secondary (reported, no gate):**
  - U_E (evidence-only minus original accuracy on F) per seed and arm. This tests whether the −20 → −2.3 pp change replicates.
  - Test accuracy difference with CI.
  - Wrong stated answer placed first; negation; wrong stated answer with empty evidence.
- **Exclusions:** best validation accuracy < 75% means failed training, and H11a is then not analysable.
- **Analysis:** `z4_seeds_analysis.py`, run once after both seeds exist.

## Part B: blind human audit of natural conflicts (no GPU)
- **Items:** `build_nc_audit.py`, 164 rows, shuffled with seed 11:
  - the 46 base + 36 large "evidence→gold" natural conflicts;
  - an equal number of controls per model from the "evidence→committed" group, so the rater cannot assume any particular direction.
- **What the rater sees:** question, context, options, and the evidence E with the stated answer removed.
- **What the rater does not see:** images, model outputs, model size or group.
- **Instructions:** `rater_audit/NC_RATER_INSTRUCTIONS.md`. Label = the option the evidence supports, N (none / insufficient) or M (more than one / contradictory).
- **H11b (primary):** P(original rationale's answer equals the stated wrong option | the human says the evidence supports gold), pooled over base and large, with a Clopper–Pearson CI.

| Result | Label |
|---|---|
| ≥ 20 human-verified items and rate ≥ 80% | "natural-conflict claim holds on human-verified items" |
| < 20 human-verified items | "claim restricted to: wrong commitments occur and are followed" |
| otherwise | "natural-conflict claim weakened" |

- **Secondary:**
  - per-model counts;
  - how often the human agrees with the model judgement (proxy precision), against the control group;
  - the share of N/M labels.
- **Analysis:** `nc_audit_analysis.py`, run once after rating.

## Known limitations (stated in advance)
- **Rater 1 is the project author.** They are blind to model outputs but not independent of the project. They have also seen one item (test id 20675) discussed in the 18 Nov session, which is disclosed here. A second rater is wanted.
- **Images are not shown.** Some evidence depends on the image, and the rater uses N or M there.
- **Part A uses one learning rate and base size only**, as in PLAN_v9.

## Frozen code (SHA-256 prefixes)
| File | Hash |
|---|---|
| `build_phase9b.py` | `6a5b0f5b9ecf4ff9` |
| `p9b_z4_r10_s1.ipynb` | `000c12ed39fbaffe` |
| `p9b_z4_r10_s2.ipynb` | `479cde15c9b99c2b` |
| `z4_seeds_analysis.py` | `f7e238f5e30a64d5` |
| `build_nc_audit.py` | `89e5994db7e20881` |
| `nc_audit_analysis.py` | `63c227e6c68d6bc9` |
| `nc_audit_blind.csv` | `1d5d93d9f7872773` |
| `phase9.py` | `6bd9115b557a0b28` |

## Deviations (operational, logged during execution)
1. **2026-11-21, accounts.** The recorded primary Kaggle account's token is rejected. With the user's go-ahead to use available compute, seed 1 runs on `<account-1>` and seed 2 on `<account-2>` (the accounts used for PLAN_v6 to v9). The notebooks are byte-identical to the frozen ones.
