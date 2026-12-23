"""PLAN_v9 (Z4) analysis, frozen before the runs: does removing stated-answer sentences from the stage-2 training
rationales reduce answer-statement dependence?   python3 z4_analysis.py --problems problems.json --splits pid_splits.json --gen_base preds.json
Arms: rate 0 = PLAN_v6 RMC seed 0 (results_p6*/rmc_s0_*); rate 0.5 / 1.0 = results_p9*/z4_r{rate}_s0_*. Writes results/z4_results.json."""
import argparse, glob, json, os
import numpy as np
import rationale_interventions as RI, battery as BT
from battery_analysis import cl_boot, cl_perm

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = {0.0: ("results_p6*", "rmc_s0"), 0.5: ("results_p9*", "z4_r0.5_s0"), 1.0: ("results_p9*", "z4_r1.0_s0")}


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
    X, N, Fb = bt["X"], bt["N"], bt["F_b"]
    am = lambda d, q: int(np.argmax(d[q]))
    R = {"arms": {}}
    follow, correct = {}, {}
    for rate, (pat, tag) in ARMS.items():
        g = lambda c: find(pat, f"{tag}_ri_{c}")
        test, val = find(pat, f"{tag}_test"), find(pat, f"{tag}_val")
        if not (test and val and g("E+T_TEXT_OTHER")):
            print(f"rate {rate}: missing outputs"); continue
        acc = lambda d, qs: 100 * float(np.mean([am(d, q) == P[q]["answer"] for q in qs if q in d]))
        val_acc = acc(val, va)
        r = {"val_acc": val_acc, "test_acc": acc(test, te), "excluded_failed_training": val_acc < 75,
             "train_stats": find(pat, f"{tag}_train_stats")}
        pick = lambda c, tgt: 100 * float(np.mean([am(g(c), q) == tgt[q] for q in Fb if q in g(c)]))
        r["S_C"] = pick("E+T_TEXT_OTHER", X)
        r["C_ONLY_minus_ORIG"] = acc(g("C_ONLY"), eng["F"]) - acc(g("ORIG"), eng["F"])
        r["E_ONLY_minus_ORIG"] = acc(g("E_ONLY"), eng["F"]) - acc(g("ORIG"), eng["F"])
        r["pickX"] = {c: pick(c, X) for c in ("E_ONLY", "B_NEG", "B_MENTION", "B_END_PLAIN", "B_CFIRST", "B_EMPTY_CWRONG", "E+T_LETTER_OTHER")}
        r["R_last"] = 50 * (np.mean([am(g("B_TWOC_XN"), q) == N[q] for q in Fb]) + np.mean([am(g("B_TWOC_NX"), q) == X[q] for q in Fb]))
        R["arms"][str(rate)] = r
        follow[rate] = np.array([am(g("E+T_TEXT_OTHER"), q) == X[q] for q in Fb], float)
        correct[rate] = np.array([am(test, q) == P[q]["answer"] for q in te], float)
        print(f"rate {rate}: val {val_acc:.2f} test {r['test_acc']:.2f} S_C {r['S_C']:.1f}  C_ONLY-ORIG {r['C_ONLY_minus_ORIG']:+.1f}  E_ONLY-ORIG {r['E_ONLY_minus_ORIG']:+.1f}  R_last {r['R_last']:.1f}{'  [EXCLUDED]' if r['excluded_failed_training'] else ''}")
    ok = [k for k in follow if not R["arms"][str(k)]["excluded_failed_training"]]
    if 0.0 in ok and 1.0 in ok:
        d = follow[1.0] - follow[0.0]; sk = [P[q]["skill"] for q in Fb]
        delta, ci, p = 100 * d.mean(), cl_boot(d, sk), cl_perm(d, sk)
        if delta <= -10 and ci[1] < 0 and p < 0.05: lab = "removing stated answers from training reduces answer-statement following"
        elif abs(delta) < 5 and p >= 0.05: lab = "no detectable training-distribution effect"
        else: lab = "partial / inconclusive"
        da = correct[1.0] - correct[0.0]; ska = [P[q]["skill"] for q in te]
        R["H9"] = {"delta_S_C_r1_minus_r0": delta, "ci_skill": ci, "p_cluster_perm": p, "label": lab,
                   "accuracy_delta_r1_minus_r0": 100 * da.mean(), "accuracy_ci_skill": cl_boot(da, ska), "accuracy_p": cl_perm(da, ska)}
        if 0.5 in ok:
            s = [R["arms"][str(k)]["S_C"] for k in (0.0, 0.5, 1.0)]
            R["H9"]["monotone_non_increasing"] = bool(s[0] >= s[1] >= s[2]); R["H9"]["S_C_by_rate"] = s
        print("H9:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R["H9"].items()})
    else:
        R["H9"] = {"label": "not analysable (rate-0 or rate-1 arm missing or excluded)"}; print(R["H9"])
    json.dump(R, open(os.path.join(HERE, "results", "z4_results.json"), "w"), indent=1, default=float)
    print("wrote results/z4_results.json")


if __name__ == "__main__":
    main()
