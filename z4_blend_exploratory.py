"""EXPLORATORY (not pre-registered; prediction committed before running, 2026-11-17).
Question: does the Z4 rate-1.0 model (trained without stated answers, so less dependent on them) become a useful
blend partner for MM-CoT base, as the rationale-free model is (+2.15 to +2.59 pp), or does it stay redundant like
the RMC (-0.01 pp)?  Same validation-tuned blend procedure as PLAN_v6 (rmc_analysis.blend).
PREDICTION: blend gain < +0.5 pp, because it still reads the same generated rationale (which states MM-CoT's answer
in 46% of questions) and should agree with MM-CoT on > 95% of questions.
Decision rule: < +0.5 -> 'reduced dependence alone does not create a second opinion' (framing unchanged: the gain
needs a partner that does not read the rationale); >= +1.5 -> 'retraining without stated answers gives a
complementary partner' (would change the remedy framing); otherwise unresolved.
python3 z4_blend_exploratory.py --problems problems.json --splits pid_splits.json"""
import argparse, json, os
import numpy as np
from rmc_analysis import find, blend, arr, correct
from battery_analysis import cl_boot, cl_perm

ap = argparse.ArgumentParser(); ap.add_argument("--problems"); ap.add_argument("--splits"); a = ap.parse_args()
P = json.load(open(a.problems)); sp = json.load(open(a.splits)); va, te = sp["val"], sp["test"]; sk = [P[q]["skill"] for q in te]
mv, mt = find("mm_base_val", "results_iap"), find("mm_base_test", "results_iap"); cm = correct(arr(mt, te), P, te)
R = {}
for tag, pat in (("rmc_s0", "results_p6*"), ("z4_r0.5_s0", "results_p9*"), ("z4_r1.0_s0", "results_p9*")):
    v, t = find(f"{tag}_val", pat), find(f"{tag}_test", pat)
    agree = float(np.mean([int(np.argmax(t[q])) == int(np.argmax(mt[q])) for q in te]))
    w, cx = blend(P, va, te, mv, mt, v, t); d = cx.astype(float) - cm.astype(float)
    R[tag] = {"agree_with_mmcot": agree, "blend_w": w, "blend_delta": 100 * d.mean(), "ci_skill": cl_boot(d, sk), "p": cl_perm(d, sk)}
    print(f"{tag}: agrees with MM-CoT {100*agree:.1f}%  blend w={w}  delta {100*d.mean():+.2f} {[round(x,2) for x in R[tag]['ci_skill']]} p={R[tag]['p']:.3f}")
g = R["z4_r1.0_s0"]["blend_delta"]
R["label"] = ("reduced dependence alone does not create a second opinion" if g < 0.5 else
              "retraining without stated answers gives a complementary partner" if g >= 1.5 else "unresolved")
print("label:", R["label"]); json.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "z4_blend_exploratory.json"), "w"), indent=1, default=float)
