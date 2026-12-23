"""PLAN_v11 Part A analysis, frozen before the runs: does the Z4 effect replicate across seeds?
Arms: rate 0 = PLAN_v6 RMC seeds 0, 1, 2; rate 1.0 = Z4 seed 0 (PLAN_v9) + seeds 1, 2 (PLAN_v11).
   python3 z4_seeds_analysis.py --problems problems.json --splits pid_splits.json --gen_base BASE.json
-> results/z4_seeds_results.json"""
import argparse, glob, json, os
import numpy as np
import rationale_interventions as RI, battery as BT
from battery_analysis import cl_boot, cl_perm

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = {0.0: [("results_p6_rmc_s0", "rmc_s0"), ("results_p6_rmc_s1", "rmc_s1"), ("results_p6_rmc_s2", "rmc_s2")],
        1.0: [("results_p9_z4_r10", "z4_r1.0_s0"), ("results_p9b*", "z4_r1.0_s1"), ("results_p9b*", "z4_r1.0_s2")]}


def find(pat, name):
    for d in sorted(glob.glob(os.path.join(HERE, pat))):
        h = glob.glob(os.path.join(d, "**", name + ".json"), recursive=True)
        if h: return json.load(open(h[0]))
    return None


def main():
    ap = argparse.ArgumentParser()
    for k in ("problems", "splits", "gen_base"): ap.add_argument("--" + k)
    a = ap.parse_args()
    P = json.load(open(a.problems)); sp = json.load(open(a.splits)); va, te = sp["val"], sp["test"]
    gen = dict(zip(te, json.load(open(a.gen_base))["preds"])); eng = RI.build(P, te, gen, "mmcot", seed=0); bt = BT.build_battery(P, eng)
    X, Fb, F = bt["X"], bt["F_b"], eng["F"]; sk = [P[q]["skill"] for q in Fb]; skt = [P[q]["skill"] for q in te]
    am = lambda d, q: int(np.argmax(d[q]))
    acc = lambda d, qs: 100 * float(np.mean([am(d, q) == P[q]["answer"] for q in qs]))
    R = {"seeds": {}}; follow, correct, ok = {0.0: [], 1.0: []}, {0.0: [], 1.0: []}, True
    for rate, runs in ARMS.items():
        for pat, tag in runs:
            g = lambda c: find(pat, f"{tag}_ri_{c}")
            test, val = find(pat, f"{tag}_test"), find(pat, f"{tag}_val")
            if not (test and val and g("E+T_TEXT_OTHER") and g("E_ONLY") and g("ORIG")):
                R["seeds"][tag] = {"status": "missing"}; ok = False; continue
            r = {"rate": rate, "val_acc": acc(val, va), "test_acc": acc(test, te),
                 "S_C": 100 * float(np.mean([am(g("E+T_TEXT_OTHER"), q) == X[q] for q in Fb])),
                 "U_E": acc(g("E_ONLY"), F) - acc(g("ORIG"), F)}
            for c in ("B_CFIRST", "B_NEG", "B_EMPTY_CWRONG"):
                if g(c): r[f"pickX_{c}"] = 100 * float(np.mean([am(g(c), q) == X[q] for q in Fb if q in g(c)]))
            r["excluded_failed_training"] = r["val_acc"] < 75
            R["seeds"][tag] = r
            if r["excluded_failed_training"]: ok = False; continue
            follow[rate].append(np.array([am(g("E+T_TEXT_OTHER"), q) == X[q] for q in Fb], float))
            correct[rate].append(np.array([am(test, q) == P[q]["answer"] for q in te], float))
        print(rate, {t: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in R["seeds"][t].items()} for _, t in runs})
    if not ok:
        R["H11a"] = {"label": "not analysable (a seed is missing or failed training)"}
    else:
        d = np.mean(follow[1.0], 0) - np.mean(follow[0.0], 0)
        delta, ci, p = 100 * d.mean(), cl_boot(d, sk), cl_perm(d, sk)
        r0_mean = float(np.mean([R["seeds"][t]["S_C"] for _, t in ARMS[0.0]]))
        new = [R["seeds"][t]["S_C"] for _, t in ARMS[1.0][1:]]
        rep = delta <= -10 and ci[1] < 0 and p < 0.05 and all(s <= r0_mean - 10 for s in new)
        fail = float(np.mean(new)) > r0_mean - 10
        lab = ("replicates: removing stated answers from training reduces answer-statement following" if rep else
               "does not replicate: the new seeds' mean S_C is within 10 pp of the rate-0 mean" if fail else "partial")
        da = np.mean(correct[1.0], 0) - np.mean(correct[0.0], 0)
        u = {k: [R["seeds"][t]["U_E"] for _, t in ARMS[k]] for k in ARMS}
        R["H11a"] = {"delta_S_C_3v3": delta, "ci_skill": ci, "p_cluster_perm": p, "rate0_mean_S_C": r0_mean,
                     "new_seed_S_C": new, "label": lab,
                     "accuracy_delta_3v3": 100 * da.mean(), "accuracy_ci_skill": cl_boot(da, skt),
                     "U_E_by_arm": u, "U_E_mean_by_arm": {str(k): float(np.mean(v)) for k, v in u.items()}}
    print("H11a:", R["H11a"])
    json.dump(R, open(os.path.join(HERE, "results", "z4_seeds_results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
