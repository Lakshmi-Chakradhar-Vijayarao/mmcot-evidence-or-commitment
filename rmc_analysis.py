"""PLAN_v6 analysis (frozen before the runs): recipe-matched control (RMC) vs IAP vs released MM-CoT; gates G1-G3.
   python3 rmc_analysis.py --problems problems.json --splits pid_splits.json --gen_base <base test rationale preds>
Reads results_iap/ (MM-CoT base, IAP seed 0) and results_p6*/ (rmc_s*, iap_s*). Writes results/rmc_results.json."""
import argparse, glob, json, os
import numpy as np
import mmcot_mismatch as M
import rationale_interventions as RI, battery as BT
from battery_analysis import cl_boot, cl_perm
from iap_analysis import arr, correct, mix, GRID

HERE = os.path.dirname(os.path.abspath(__file__))


def find(name, pat="results_p6*"):
    for d in sorted(glob.glob(os.path.join(HERE, pat))):
        h = glob.glob(os.path.join(d, "**", name + ".json"), recursive=True)
        if h: return json.load(open(h[0]))
    return None


def blend(P, va, te, mv, mt, sv, st):
    pmv, psv = arr(mv, va), arr(sv, va)
    vacc = {w: correct(mix(pmv, psv, w), P, va).mean() for w in GRID}
    b = max(vacc.values()); w = min(x for x in GRID if vacc[x] == b)
    return w, correct(mix(arr(mt, te), arr(st, te), w), P, te)


def main():
    ap = argparse.ArgumentParser()
    for k in ("problems", "splits", "gen_base"): ap.add_argument("--" + k)
    a = ap.parse_args()
    P = json.load(open(a.problems)); sp = json.load(open(a.splits)); va, te = sp["val"], sp["test"]
    sk = [P[q]["skill"] for q in te]
    mv, mt = find("mm_base_val", "results_iap"), find("mm_base_test", "results_iap")
    cm = correct(arr(mt, te), P, te)
    models = {}
    for s in (0, 1, 2):
        for kind in ("rmc", "iap"):
            v, t = find(f"{kind}_s{s}_val"), find(f"{kind}_s{s}_test")
            if kind == "iap" and s == 0:
                v, t = find("iap_val", "results_iap"), find("iap_test", "results_iap")
            if v and t: models[(kind, s)] = (v, t)
    R = {"available": [f"{k}_s{s}" for k, s in models], "per_model": {}}
    print("available:", R["available"])
    C = {}
    for (kind, s), (v, t) in models.items():
        c = correct(arr(t, te), P, te); C[(kind, s)] = c
        w, cx = blend(P, va, te, mv, mt, v, t); d = cx.astype(float) - cm.astype(float)
        R["per_model"][f"{kind}_s{s}"] = {"acc_test": 100 * c.mean(), "acc_val": 100 * correct(arr(v, va), P, va).mean(),
                                          "blend_w": w, "blend_acc": 100 * cx.mean(), "blend_delta": 100 * d.mean(),
                                          "blend_ci_skill": cl_boot(d, sk), "blend_p_perm": cl_perm(d, sk)}
        r = R["per_model"][f"{kind}_s{s}"]
        print(f"  {kind}_s{s}: test {r['acc_test']:.2f}  val {r['acc_val']:.2f}  blend(w={w}) {r['blend_acc']:.2f}  Δ {r['blend_delta']:+.2f} {[round(x,2) for x in r['blend_ci_skill']]}")
    rs = [s for k, s in models if k == "rmc"]; ia = [s for k, s in models if k == "iap"]
    if rs and ia:
        cr = np.mean([C[("rmc", s)] for s in rs], 0); ci = np.mean([C[("iap", s)] for s in ia], 0)
        d = cr - ci; delta = 100 * d.mean(); ci_ = cl_boot(d, sk); p = cl_perm(d, sk)
        if delta >= 1 and p < 0.05 and ci_[0] > 0: g1 = "rationale helps under the matched recipe"
        elif delta <= -1 and p < 0.05 and ci_[1] < 0: g1 = "rationale hurts under the matched recipe"
        elif abs(delta) < 1 and p >= 0.05: g1 = "no measurable accuracy benefit from the rationale"
        else: g1 = "inconclusive"
        R["G1"] = {"rmc_seeds": rs, "iap_seeds": ia, "delta": delta, "ci_skill": ci_, "p_perm": p, "label": g1,
                   "rmc_acc_mean": 100 * cr.mean(), "iap_acc_mean": 100 * ci.mean(),
                   "rmc_acc_sd": float(np.std([100 * C[("rmc", s)].mean() for s in rs], ddof=1)) if len(rs) > 1 else None,
                   "iap_acc_sd": float(np.std([100 * C[("iap", s)].mean() for s in ia], ddof=1)) if len(ia) > 1 else None,
                   "rmc_vs_released_mmcot": 100 * (cr.mean() - cm.mean())}
        print("G1:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R["G1"].items()})
    if rs:
        bd = np.mean([R["per_model"][f"rmc_s{s}"]["blend_delta"] for s in rs])
        g2 = ("an independent rationale-reading partner is largely redundant" if bd <= 0.5 else
              "independent weights suffice for the blend gain" if bd >= 1.5 else "unresolved")
        R["G2"] = {"rmc_blend_delta_mean": bd, "iap_blend_delta_mean": float(np.mean([R["per_model"][f"iap_s{s}"]["blend_delta"] for s in ia])) if ia else None, "label": g2}
        print("G2:", R["G2"])
        # G3 + battery on RMC
        gen = dict(zip(te, json.load(open(a.gen_base))["preds"])); eng = RI.build(P, te, gen, "mmcot", seed=0); bt = BT.build_battery(P, eng)
        X, N = bt["X"], bt["N"]; prof = {}
        for s in rs:
            g = lambda c: find(f"rmc_s{s}_ri_{c}")
            pick = lambda c, tgt: 100 * float(np.mean([int(np.argmax(g(c)[q])) == tgt[q] for q in bt["F_b"] if q in g(c)]))
            acc = lambda c: 100 * float(np.mean([int(np.argmax(g(c)[q])) == (eng["P_perm"] if c == "PERM" else P)[q]["answer"] for q in g(c)]))
            e = {"S_C": pick("E+T_TEXT_OTHER", X), "U_E": acc("E_ONLY") - acc("ORIG"), "C_ONLY_minus_ORIG": acc("C_ONLY") - acc("ORIG"),
                 "PERM_minus_ORIG": acc("PERM") - acc("ORIG"), "I_R": acc("ORIG") - acc("FOREIGN_DIFF"),
                 "pickX": {c: pick(c, X) for c in ("E_ONLY", "B_NEG", "B_MENTION", "B_END_PLAIN", "B_CFIRST", "B_TWOC_XN", "B_TWOC_NX", "B_EMPTY_CWRONG", "E+T_LETTER_OTHER")}}
            e["R_last"] = 50 * (np.mean([int(np.argmax(g("B_TWOC_XN")[q])) == N[q] for q in bt["F_b"]]) +
                                np.mean([int(np.argmax(g("B_TWOC_NX")[q])) == X[q] for q in bt["F_b"]]))
            e["NEG_pull"] = e["pickX"]["B_NEG"] - e["pickX"]["E_ONLY"]; e["MENTION_pull"] = e["pickX"]["B_MENTION"] - e["pickX"]["E_ONLY"]
            e["position"] = e["pickX"]["B_END_PLAIN"] - e["pickX"]["B_CFIRST"]
            prof[f"rmc_s{s}"] = e
            print(f"  rmc_s{s} profile: S_C {e['S_C']:.1f}  U_E {e['U_E']:+.1f}  C_ONLY-ORIG {e['C_ONLY_minus_ORIG']:+.1f}  NEG {e['NEG_pull']:+.1f}  MENTION {e['MENTION_pull']:+.1f}  position {e['position']:+.1f}  R_last {e['R_last']:.1f}")
        sc_mean = float(np.mean([v["S_C"] for v in prof.values()]))
        R["G3"] = {"S_C_mean": sc_mean, "label": "commitment regime arises from the training format" if sc_mean >= 50 else "regime is checkpoint-specific"}
        R["rmc_profile"] = prof
        print("G3:", R["G3"])
    json.dump(R, open(os.path.join(HERE, "results", "rmc_results.json"), "w"), indent=1, default=float)
    print("wrote results/rmc_results.json")


if __name__ == "__main__":
    main()
