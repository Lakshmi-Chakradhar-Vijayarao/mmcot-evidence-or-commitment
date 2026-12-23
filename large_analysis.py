"""Large-model replication (PLAN_v2 secondary): paired tests vs L_BASE, image subset, rationale-dependence strata.
   python3 large_analysis.py problems.json pid_splits.json  -> results/large_results.json"""
import sys, json, glob, os, numpy as np
import mmcot_mismatch as M
HERE = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(HERE, "results_sprintD", "out")
P = json.load(open(sys.argv[1])); te = json.load(open(sys.argv[2]))["test"]
st = json.load(open(f"{O}/L_conditions_meta.json"))["strata"]
C = {os.path.basename(p)[6:-5]: M.correctness(P, te, json.load(open(p))["preds"]) for p in glob.glob(f"{O}/preds_L_*.json")}
lab = lambda k: np.array([st[q][k] for q in te]); R = {"conditions": {}}
b = C["L_BASE"]
for k, c in sorted(C.items()):
    d, lo, hi = M.paired_bootstrap(b, c); mc = M.mcnemar_exact(b, c)
    R["conditions"][k] = dict(acc=100 * c.mean(), delta=d, ci=[lo, hi], p=mc["p"])
img = lab("has_img")
for k in ("L_IMG_blank", "L_IMG_swap"):
    d, lo, hi = M.paired_bootstrap(b[img], C[k][img]); R[k + "_on_image_questions"] = dict(n=int(img.sum()), base=100 * b[img].mean(), cond=100 * C[k][img].mean(), delta=d, ci=[lo, hi], p=M.mcnemar_exact(b[img], C[k][img])["p"])
corr, wrong = lab("gen_mentions_correct"), lab("gen_mentions_only_wrong")
R["E1"] = {name: dict(n=int(m.sum()), acc=100 * b[m].mean(), ci=[100 * x for x in M.wilson(int(b[m].sum()), int(m.sum()))])
           for name, m in [("names correct", corr), ("names neither", ~corr & ~wrong), ("names only wrong", wrong)]}
R["gen_mentions_correct_rate"] = 100 * corr.mean(); R["gen_mentions_only_wrong_rate"] = 100 * wrong.mean()
json.dump(R, open(os.path.join(HERE, "results", "large_results.json"), "w"), indent=1, default=float)
for k, v in R["conditions"].items(): print(f"{k:22s} {v['acc']:6.2f}  d={v['delta']:+.2f} [{v['ci'][0]:+.2f},{v['ci'][1]:+.2f}] p={v['p']:.3g}")
for k in ("L_IMG_blank", "L_IMG_swap"): v = R[k + "_on_image_questions"]; print(f"{k} on {v['n']} image qs: {v['base']:.2f} -> {v['cond']:.2f}  d={v['delta']:+.2f} [{v['ci'][0]:+.2f},{v['ci'][1]:+.2f}] p={v['p']:.3g}")
for k, v in R["E1"].items(): print(f"E1 {k:17s} n={v['n']:5d} acc={v['acc']:.2f} [{v['ci'][0]:.1f},{v['ci'][1]:.1f}]")
print(f"rationale names correct {R['gen_mentions_correct_rate']:.1f}% | only wrong {R['gen_mentions_only_wrong_rate']:.1f}%")
