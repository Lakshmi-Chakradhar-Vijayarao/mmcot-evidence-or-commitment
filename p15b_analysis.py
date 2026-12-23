"""PLAN_v15 Part B (H15b), frozen before any run: training-time rationale reliability at fixed format.
   python3 p15b_analysis.py --problems data_sqa/problems.json -> results/p15b_results.json
Arms R0 / Rhalf / Rnat (seeds 0, 1; per-question values averaged over seeds) vs PLAN_v12 MM-CoT keep (s0, s1)."""
import argparse, glob, json, os
import numpy as np
from battery_analysis import cl_boot, cl_perm
from p13a_analysis import load

HERE = os.path.dirname(os.path.abspath(__file__))


def preds(tag, name="test"):
    out = []
    for s in (0, 1):
        h = sorted(glob.glob(os.path.join(HERE, "results*", "**", f"{tag.format(s)}_{name}.json"), recursive=True))
        if len(h) != 1: raise FileNotFoundError((tag, s, name, h))
        out.append({q: int(np.argmax(v)) for q, v in json.load(open(h[0])).items()})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--problems"); a = ap.parse_args()
    P = json.load(open(a.problems)); gold = lambda q: P[q]["answer"]
    meta = load("results_ri_base/out/ri_base_meta.json"); F, K = meta["F"], meta["target"]["ORIG"]
    te = list(json.load(open(sorted(glob.glob(os.path.join(HERE, "results*", "**", "p12mm_keep_s0_test.json"), recursive=True))[0])))
    NAT = [q for q in F if K[q] != gold(q)]; FC = [q for q in F if K[q] == gold(q)]
    SETS = {"NAT": NAT, "NAT_IMG": [q for q in NAT if P[q].get("image")], "FC": FC, "ALL": te}
    arms = {"keep": preds("p12mm_keep_s{}"), "R0": preds("p15_R0_s{}"), "Rhalf": preds("p15_Rhalf_s{}"), "Rnat": preds("p15_Rnat_s{}")}
    blank = {k: preds(f"p15_{k}_s{{}}", "test_IMG_blank") for k in ("R0", "Rhalf", "Rnat")}
    iap = [{q: int(np.argmax(v)) for q, v in json.load(open(f"{HERE}/results_p10_base_s{s}/out/iap20_base_s{s}_test.json")).items()} for s in (0, 1, 2)]
    acc = lambda S, q: np.mean([s[q] == gold(q) for s in S]); fol = lambda S, q: np.mean([s[q] == K[q] for s in S])
    R = {"sets_n": {k: len(v) for k, v in SETS.items()}, "acc": {}, "follow_NAT": {}, "contrasts": {}, "fallback_NAT": {}}
    for k, S in arms.items():
        R["acc"][k] = {n: 100 * float(np.mean([acc(S, q) for q in qs])) for n, qs in SETS.items()}
        R["follow_NAT"][k] = 100 * float(np.mean([fol(S, q) for q in NAT]))
    for k, S in blank.items():
        R["acc"][k + "_IMG_blank"] = {"NAT": 100 * float(np.mean([acc(S, q) for q in NAT]))}

    def contrast(x, y, qs):
        d = np.array([acc(arms[x], q) - acc(arms[y], q) for q in qs]); sk = [P[q]["skill"] for q in qs]
        return {"delta": 100 * float(d.mean()), "ci": cl_boot(d, sk), "p": cl_perm(d, sk)}
    for name, (x, y) in {"format_R0_minus_keep": ("R0", "keep"), "reliability_Rnat_minus_R0": ("Rnat", "R0"),
                         "half_Rhalf_minus_R0": ("Rhalf", "R0"), "Rnat_minus_Rhalf": ("Rnat", "Rhalf")}.items():
        R["contrasts"][name] = {n: contrast(x, y, SETS[n]) for n in ("NAT", "FC", "ALL")}
    pi = {q: np.mean([d[q] == gold(q) for d in iap]) for q in NAT}
    for k in ("R0", "Rhalf", "Rnat"):
        S = arms[k]; res = np.array([acc(S, q) - np.mean([s[q] != K[q] for s in S]) * pi[q] for q in NAT])
        R["fallback_NAT"][k] = {"residual": 100 * float(res.mean()), "ci": cl_boot(res, [P[q]["skill"] for q in NAT])}
    A = R["contrasts"]["format_R0_minus_keep"]["NAT"]; B = R["contrasts"]["reliability_Rnat_minus_R0"]["NAT"]
    pos = lambda c: c["ci"][0] > 0
    R["H15b"] = ("both contribute" if pos(A) and pos(B) else "reliability drives recovery" if pos(B) and B["delta"] >= 10
                 else "format drives recovery" if pos(A) and A["delta"] >= 10 else
                 "small effects only" if pos(A) or pos(B) else "neither (inconclusive)")
    R["monotone_NAT"] = R["acc"]["R0"]["NAT"] <= R["acc"]["Rhalf"]["NAT"] <= R["acc"]["Rnat"]["NAT"]
    R["no_accuracy_cost_Rnat"] = all(abs(c) <= 1.5 for c in contrast("Rnat", "keep", te)["ci"])
    json.dump(R, open(os.path.join(HERE, "results", "p15b_results.json"), "w"), indent=1, default=float)
    print(json.dumps({k: R[k] for k in ("acc", "follow_NAT", "H15b", "monotone_NAT", "no_accuracy_cost_Rnat")}, indent=1, default=float))
    print(json.dumps(R["contrasts"], indent=1, default=float))


if __name__ == "__main__":
    main()
