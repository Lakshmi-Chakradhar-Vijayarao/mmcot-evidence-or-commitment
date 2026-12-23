# PLAN_v13 Part A result (analysis run once, 2026-11-23; `results/p13a_results.json`)

- Script `p13a_analysis.py`, hash `de9625ca7201465b`, frozen in e0d5bb9 before running.
- Inputs: existing PLAN_v12 test outputs (mm 2 seeds, dec 3 seeds) on the released MM-CoT base stage-1 rationales.
- Labels from ScienceQA `problems.json`.
- Corrupt minus keep, paired by question, skill-clustered 95% CI.
- Sets:
  - NAT: the stated option is wrong, n = 273;
  - NAT_EG: NAT where the released reader's evidence-only answer is gold, n = 46;
  - NAT_IMG: NAT with an image, n = 197;
  - FC: the stated option is gold, n = 1,692;
  - OUT: no single stated option, n = 2,276.

## Primary (H13a: corrupt − keep, accuracy on NAT)
| Reader | keep | corrupt | Δ [CI], p | Label |
|---|---|---|---|---|
| mm (FLAN-Alpaca + ViT) | 1.1 | 6.4 | +5.3 [2.3, 10.0], p < 0.001 | **partial** |
| dec (Qwen2.5-0.5B) | 1.1 | 4.9 | +3.8 [1.9, 7.1], p < 0.001 | **partial** |

## Follow rate of the wrong stated answer (%)
| | Constructed conflict, S_C (PLAN_v12) | NAT natural error | NAT_EG (evidence alone gives gold) |
|---|---|---|---|
| mm keep → corrupt | 94.1 → 11.6 | 98.0 → 92.5 | 93.5 → 79.3 |
| dec keep → corrupt | 97.6 → 13.8 | 98.9 → 93.8 | 93.5 → 80.4 |

## Secondary (corrupt − keep, accuracy)
| Set | mm | dec |
|---|---|---|
| NAT_EG | +14.1 [5.3, 25.0] (6.5 → 20.7) | +10.1 [4.1, 17.4] (6.5 → 16.7) |
| NAT_IMG | +4.6 [1.5, 11.3] (0.0 → 4.6) | +2.7 [0.9, 6.5] (0.0 → 2.7) |
| FC | −1.9 [−3.2, −1.0] | −2.3 [−3.6, −1.2] |
| OUT | −0.1 [−0.7, 0.5] | +0.1 [−0.5, 0.7] |

- Remove (Z4) on NAT: no change in either reader (mm 1.1 → 1.1; dec 1.1 → 1.3). This repeats `z4_natural_exploratory`.

## Predictions vs outcome
- **Label:** "partial" in both readers, as predicted.
- **NAT accuracy:** predicted 5–15%. mm 6.4 is inside; dec 4.9 is just below.
- **NAT follow rate: prediction wrong.** I predicted 60–85%; observed 92.5% (mm) and 93.8% (dec).
- **NAT_EG gain: below prediction.** I predicted +20 to +50; observed +14 (mm) and +10 (dec).
- **FC cost:** predicted −1 to −3; observed −1.9 and −2.3.

## Reading
1. **Constructed-conflict suppression barely transfers to natural errors.**
   - Corrupt training cuts following of a wrong stated answer by about 83 pp when the evidence is correct (S_C).
   - It cuts following by only 5 pp when the rationale is naturally wrong.
   - In natural errors the evidence and the stated answer usually agree, so the rationale is wrong but internally consistent. No conflict is there to detect.
   - Even where the evidence alone points to gold (NAT_EG), the corrupt reader still follows the wrong stated answer about 80% of the time.
   - The S_C / BCT-style follow rate on constructed conflicts therefore overstates practical robustness by a wide margin.
2. **The small natural-error gain is paid for on correct rationales.**
   - The gain on NAT is about +14 questions (mm).
   - The loss on FC is about −32 questions.
   - This accounts for the overall −0.46 / −0.61 accuracy cost reported in PLAN_v12.
3. **Image questions are never recovered by the keep reader (0.0%).** Corrupt reaches 4.6 / 2.7.
   - On natural errors with an image, none of these readers takes the right answer from the image.
   - This is consistent with stage 2 ignoring the image (blank/swap n.s.).
4. **For Part B (cross-fitting):**
   - Training on naturally wrong, internally consistent rationales is the untested case. The corrupt arm only ever saw an inconsistent one: correct evidence with a swapped answer.
   - The baseline to beat is corrupt at 6.4 / 4.9 on NAT, not keep at 1.1.
   - Any claimed image-based recovery needs the image-blank check.

**Limits:**
- One stage-1 model (MM-CoT base) defines NAT.
- n = 273, and n = 46 for NAT_EG.
- NAT_IMG is a proxy (questions with an image), not a misread label.

# Part A2 result (run once, 2026-11-23; `results/p13a2_results.json`; script hash frozen in 290e20a)
- C2: the released answer model trained further on out-of-sample validation rationales from the released stage 1.
- C0: the same continued training on gold rationales.
- 5 seeds each; 0 parse failures.

| Set | C0 accuracy | C2 accuracy | Δ [CI], p | Follow-rate C0 → C2 |
|---|---|---|---|---|
| NAT (n = 273) | 1.1 | 9.7 | **+8.6 [4.0, 13.1]**, p < 0.001 → **partial** | 97.8 → 87.1 |
| NAT_EG (46) | 6.5 | 15.7 | +9.1 [3.0, 16.8] | 93.5 → 84.3 |
| NAT_IMG (197) | 0.0 | 10.6 | **+10.6 [5.0, 16.0]** | 98.5 → 85.0 |
| FC (1,692) | 99.8 | 98.3 | −1.5 [−2.9, −0.5] | |
| OUT (2,276) | 85.9 | 86.0 | +0.1 [−1.0, 1.2] | |

**Predictions:**
- Held: label partial; NAT accuracy 9.7 (predicted 5–15); follow rate 87.1 (predicted 80–92); FC −1.5 (predicted −1 to −3).
- Missed: the NAT_EG gain, +9.1, is just under the predicted +10 to +30.

**Reading (descriptive comparison with corrupt; the base models differ):**
- **Out-of-sample rationales recover more than constructed corruption.** On natural errors, C2 gains +8.6 vs corrupt's +5.3 (mm). The most striking gap is on image questions: +10.6 vs +4.6.
- C2 trained on only the validation split (about 4.2k rationales, one "fold") and from the released checkpoint. It still falls short of the 10 pp "recovers" bar.
- **Both pay on correct rationales** (−1.5 to −2.3). That is the trade-off still to beat.
- **For Part B:**
  - Full-train cross-fitting, with 3× the out-of-sample data, is the direct scale-up of the condition that works best so far.
  - The NAT_IMG gain is the first sign that out-of-sample training moves recovery on image questions.
  - Whether that recovery comes *from the image* is not shown here. No image-blank condition exists for C2. Part B must include one.
