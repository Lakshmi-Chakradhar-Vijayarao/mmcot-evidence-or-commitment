# PLAN_v18: training wrong-share dose on M3CoT

Frozen 2026-12-10, before any PLAN_v18 run. No PLAN_v18 output exists.

## Question
- PLAN_v17 replicated the exposure effect on M3CoT (E = Rnat − Rfix = +28.8 on NAT, F-41). Unlike ScienceQA, recovery cost a lot on correct stated answers: FC 63.7 for Rnat vs 97.6 for Rfix, against 95.1 on ScienceQA.
- Two explanations are on file:
  - **mix:** the training mix differs. 56.7% of M3CoT's training rationales that state one option state a wrong one, against 18.9% on ScienceQA.
  - **signal:** M3CoT's question-only signal is weak (IAP17 F accuracy about 47%), so a reader that departs on question-only grounds cannot tell wrong stated answers from right ones.
- **What existing data cannot answer:** M3CoT has only the two endpoints, 0% (Rfix) and 56.7% (Rnat). ScienceQA has a dose curve (R0 0%, Rhalf 11.1%, Rnat 18.9%; PLAN_v15 Part B) but only at low shares, and with a strong question-only signal.

## Fact computed on validation before this plan (disclosed)
The PLAN_v16 rule was applied to IAP17 validation probabilities: depart from the stated option K to IAP17's top option when the top option's margin over K is ≥ τ. This traces the question-only frontier on val-F (NAT 489, FC 376; mean of IAP17 seeds 0 and 1):

| τ | departure NAT | departure FC | ratio | NAT acc | FC acc |
|---|---|---|---|---|---|
| 0.0 | 54.7 | 33.1 | 1.65 | 32.0 | 66.9 |
| 0.3 | 35.0 | 21.9 | 1.59 | 18.9 | 78.1 |
| 0.5 | 27.1 | 16.1 | 1.68 | 15.1 | 83.9 |
| 0.7 | 20.2 | 10.8 | 1.88 | 12.3 | 89.2 |
| 0.9 | 13.6 | 7.6 | 1.79 | 9.1 | 92.4 |

- On M3CoT, question-only departures are 1.6–1.9 times as frequent on NAT as on FC at every threshold. On test, Rnat's ratio is 1.5 (P17 exploratory).
- So a reader that departs on question-only grounds cannot reach ScienceQA's ratio (7.7) at any training mix. The departure ratio is therefore **reported, not tested**.
- The discriminating quantity is where each dose arm sits relative to this frontier at matched FC accuracy.

## Arms
All use the PLAN_v17 stage-2 recipe (`phase17.s2`, unchanged; `phase17.py` hash `3017c2a8504d9e12`), the PLAN_v17 inputs (dataset `<account>/mmcot-p17-inputs`, hashes in PLAN_v17 Amendment 2), and the same 7,859 training questions.

- **D19** and **D38**:
  - Start from Rnat (out-of-fold rationales).
  - Replace a random subset of the wrong-stated rationales with their Rfix version (`phase17.arm_rationales("Rfix")`: `fix_option`, or removal of the commitment where the edit fails, exactly as in the Rfix arm).
  - The subset is the first k questions of one permutation (seed 18) of the 3,377 wrong-stated questions. k is the smallest value that brings the wrong share among rationales stating exactly one option (`phase17.stated`, the G2 / PLAN_v15 denominator) to the target or below.
  - Code: `phase18.dose_rationales`.
- **Realised (built locally from the frozen inputs):**

  | Arm | Corrected | Of which removed | Wrong stated / stated | Wrong share |
  |---|---|---|---|---|
  | D38 | 1,124 | 21 | 2,253 / 5,931 | 38.0% |
  | D19 | 2,255 | 43 | 1,122 / 5,909 | 19.0% |

  - D38's corrected set is a subset of D19's.
  - The rationales are identical across training seeds and deterministic (rebuild identical).
- **Endpoints (existing PLAN_v17 outputs, unchanged):** Rfix (0%, all 3,377 corrected by the same edit) and Rnat (56.7%). The four arms therefore lie on one curve.
- Seeds 0 and 1 per dose arm: 4 runs.

## Analysis (`p18_analysis.py`, run once on test after all 4 runs are verified)
- **Sets:** as in PLAN_v17. F = the full stage-1 rationale states one option (n = 1,813); NAT = that option is wrong (989); FC = it is right (824).
- **Per-question accuracy** is averaged over the two seeds.
- **CIs:** skill-clustered 95% bootstrap and sign-flip p.
  - M3CoT has 8 skill clusters, so the smallest attainable p is 2/2⁸ ≈ 0.008 and CIs are coarse.
- **Reported per arm:** accuracy on NAT, FC and F; departure rate from K on NAT and FC; their ratio (descriptive); agreement with IAP17 on F.
- **Frontier match:** for each arm and IAP17 seed, τ comes from a grid of 0–1 in steps of 0.001, chosen so the rule's test FC accuracy is closest to the arm's FC accuracy (ties to the smaller τ).
  - **Frontier residual** = arm NAT accuracy − matched-rule NAT accuracy, with the rule averaged over the two IAP17 seeds.
  - The FC match gap is reported. Rule FC cannot fall below its τ = 0 value, so an arm below that is matched at τ = 0 with a negative gap; this applies to Rnat.

### H18a (primary): the training mix sets the operating point
- **Contrast:** D19 − Rnat.
- **"dose sets operating point":** FC CI lower bound > 0 **and** NAT CI upper bound < 0.
- **Kill, "flat":** the FC lower bound ≤ 0 **and** the NAT upper bound ≥ 0. The mix would then not move the reader; the M3CoT FC cost would lie in the data, not the mix.
- **"partial":** anything else.
- Monotone order of the means across Rfix, D19, D38, Rnat (FC falling, NAT rising) is reported.

### H18b: dose arms stay on the question-only frontier
- **Label per dose arm (D19, D38):**
  - "on frontier": residual CI includes 0;
  - "above frontier": lower bound > 0;
  - "below frontier": upper bound < 0.
- **"above frontier"** at a lower mix would mean the reader uses signal beyond question-only knowledge (rationale or image) to pick which stated answers to reject. This is the only outcome that supports selective evidence use.
- **"on frontier"** means the mix chooses a point on a trade-off fixed by the data's question-only signal (the **signal** explanation for the selectivity gap).

### Other contrasts (reported)
D38 − Rnat, D19 − D38, D19 − Rfix and D38 − Rfix, on NAT, FC and F.

## Predictions (committed before any run)
- **H18a: "dose sets operating point".**
  - ScienceQA's own curve was monotone: NAT 2.4 / 15.4 / 29.9 and FC 99.9 / 98.0 / 95.1 at 0 / 11.1 / 18.9%.
  - **D19:** FC 80–93, NAT 8–20.
  - **D38:** FC 70–85, NAT 15–28.
  - Monotone means: yes.
- **H18b: "on frontier" for both D19 and D38** (residual within ±5 points).
  - This is the outcome I expect, from the val frontier above and Rnat ≈ IAP17 on test (agreement 63.8% vs the 71.0% IAP17 seed-to-seed reference).
  - "above frontier" would be a surprise and the more interesting result.
- **Selectivity (descriptive):** D19 and D38 ratio 1.4–2.2, i.e. far below ScienceQA's 7.7 at the same 19% mix. This is the comparison that separates **mix** from **signal**: same mix as ScienceQA, different ratio → signal.

## Runs and accounts
- **Notebooks** `p18_{D19,D38}_s{0,1}.ipynb` are built by `build_phase18.py`. They are the PLAN_v17 stage-2 notebook with `phase18.py` added and the arm built by `phase18.dose_rationales`.
- **Output tags** are `p17_D19_s*` and `p17_D38_s*` (set by `phase17.s2`), in `results_p18_<arm>_s<seed>/`. No existing file has these names.
- **Accounts** (<account-2> has no weekly GPU quota left):
  - <account-3>: `p18_D19_s0`, `p18_D38_s1`.
  - <account-4>: `p18_D19_s1`, `p18_D38_s0`.
  - Each arm's two seeds run on different accounts.
- **Expected runtime:** about 3.4 h of training per run (PLAN_v17 stage 2: 12,031–12,068 s) plus setup and scoring.
- **Verification before analysis:**
  - Each run's `phase17.py` and `phase18.py` hashes match.
  - The executed code cells match the frozen notebook.
  - The arm stats equal the local table above.
  - Logs are scanned for error lines only; the test-accuracy lines printed by the training code are not read before the analysis.
- **Dry run:** `p18_analysis.py --dry` on val with stand-in arms passed. It prints counts, τ and FC match gaps only.

## Frozen files
| File | sha256[:16] |
|---|---|
| `phase17.py` | `3017c2a8504d9e12` |
| `phase18.py` | `6bf5e4d7bb669cde` |
| `build_phase18.py` | `8b44c99b266853eb` |
| `p18_analysis.py` | `274e2c3c15453255` |
| `p18_D19_s0.ipynb` | `b578a8c26a3b4c59` |
| `p18_D19_s1.ipynb` | `ce7f258c7edb56d8` |
| `p18_D38_s0.ipynb` | `5b5f3f9f41b6be52` |
| `p18_D38_s1.ipynb` | `ba2c4bf3c7e16a1e` |

`p17_analysis.py` (`b16ff96e16c7eb66`) is imported for `probs` and `rule` and is unchanged.

**Execution note (2026-12-10):** pushes.
- `p18_D19_s1` and `p18_D38_s0` were pushed on <account-4>; the launcher checked hashes and job cells.
- `p18_D19_s0` and `p18_D38_s1` were refused on <account-3>: its weekly GPU quota is used up. <account-2> is also out of quota.
- **Account change:** both move to <account-4> and are pushed when its two running sessions finish, if its remaining weekly quota covers them. Otherwise they are pushed on whichever of the three accounts first has quota after its weekly reset.
- The notebooks are unchanged. Account does not enter the analysis.

**Execution note (2026-12-11 01:40):** first two runs verified.
- `p18_D19_s1` and `p18_D38_s0` (<account-4>) completed.
- Each run's `phase17.py` (3017c2a8504d9e12) and `phase18.py` (6bf5e4d7bb669cde) hashes match. The executed code cells equal the frozen notebooks.
- Arm stats equal the local table: D19 2,255 / 43 / 1,122 of 5,909; D38 1,124 / 21 / 2,253 of 5,931.
- No error lines in either log; test-accuracy lines were not read.
- Outputs are in `results_p18_{D19_s1,D38_s0}/`; the module copies and the input-rationale copies Kaggle wrote to `out/` were dropped.
- `p18_D19_s0` and `p18_D38_s1` were then refused on all three accounts (weekly GPU quota reached).
- They are pushed unchanged on the first account whose quota resets. The analysis waits for all four runs.

**Execution note (2026-12-12 05:56):** `p18_D19_s0` and `p18_D38_s1` were pushed unchanged on <account-2> after its weekly quota reset. The launcher checked hashes and job cells.

**Execution note (2026-12-12):** last two runs verified.
- `p18_D19_s0` and `p18_D38_s1` (<account-2>) completed.
- `phase17.py` (3017c2a8504d9e12) and `phase18.py` (6bf5e4d7bb669cde) hashes match. The executed code cells equal the frozen notebooks.
- Arm stats equal the local table.
- No error lines in either log; test-accuracy lines were not read.
- All four runs are verified; `p18_analysis.py` is run once next.
