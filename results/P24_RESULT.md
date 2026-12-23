# PLAN_v24 result: keep/IAP17 blend on M3CoT test (run once, 18 Dec 2026)

Script `p24_blend.py` (sha256[:16] bda500ab6a8a4761, frozen in PLAN_v24 §8, commit 8a021d2). Output `results/p24_results.json`.

**Verdict (§5): mixed.** Δ = +1.04 pp meets the size bar, but the skill-clustered 95% CI [−0.58, +4.96] includes 0 and the permutation p = 0.28 (8 skill clusters).

| Model | ALL (2,318) | NAT (989, stated option wrong) | FC (824, stated option right) |
|---|---|---|---|
| keep | 45.8 | 3.7 | 97.7 |
| IAP17 (rationale-free) | 46.7 | 31.7 | 65.8 |
| blend (w_0 = 1.0, w_1 = 0.9) | 46.9 | 24.9 | 74.5 |

- Primary Δ blend − keep, ALL: +1.04 pp; cluster CI [−0.58, 4.96]; item bootstrap CI [−0.69, 2.83]; exact McNemar on pooled seed pairs p = 0.18 (634 fixed, 586 broken).
- Blend − IAP17, ALL: +0.17 pp [−0.51, 1.66], p = 0.79. Validation pushed the weight to (nearly) the rationale-free model, so the blend adds nothing beyond IAP17.
- The trade: NAT +21.1 pp [17.4, 26.0] against FC −23.2 pp [−25.3, −21.8]. Follow rate of the stated answer on NAT: keep 93.1, blend 54.8, IAP17 44.8.

**Reading.** On ScienceQA the blend gained +2.15 pp because the rationale is right most of the time and the independent path fixes the minority of wrong-rationale items at little cost. On M3CoT the stage-1 rationale's stated option is wrong on 989 of 1,813 items where one is stated, so the validation-tuned blend leans almost entirely on the rationale-free model; what it gains on wrong-rationale items it loses on right-rationale items. The commitment finding replicates (keep follows the stated answer on 93.1% of NAT items); the blend as a fix does not transfer as a clear gain.

**For Paper 0.** The solution is confirmed on ScienceQA only. On M3CoT the direction is the same and the point estimate is at the bar, but the interval includes zero and the blend reduces to the rationale-free model. Report as mixed, with the trade table. Limits: component test outputs had been opened before (PLAN_v24 §2); 8 skill clusters.
