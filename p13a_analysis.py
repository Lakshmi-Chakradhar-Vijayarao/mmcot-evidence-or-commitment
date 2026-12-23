"""PLAN_v13 Part A analysis, frozen before running (docs/preregistration/PLAN_v13.md).
Natural-error recovery of the PLAN_v12 readers on the released MM-CoT base stage-1 rationales.
   python3 p13a_analysis.py --problems problems.json -> results/p13a_results.json
The natural-error set and stated options come from results_ri_base/out/ri_base_meta.json (F, target.ORIG); the
evidence-only split from results_ri_base/out/ri_base_E_ONLY.json. Per-question values averaged over seeds; arm minus
keep paired by question; skill-clustered bootstrap CI and cluster permutation p (battery_analysis)."""
import argparse, glob, json, os
import numpy as np
from battery_analysis import cl_boot, cl_perm

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = {"mm": [0, 1], "dec": [0, 1, 2]}


def load(pat):
    h = sorted(glob.glob(os.path.join(HERE, pat), recursive=True))
    if not h: raise FileNotFoundError(pat)
    return json.load(open(h[0]))


def label(d, ci, p):
    if d >= 10 and ci[0] > 0 and p < 0.05: return "recovers"
    if abs(d) < 5 and p >= 0.05: return "no recovery"
    return "partial"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--problems"); a = ap.parse_args()
    P = json.load(open(a.problems))
    meta = load("results_ri_base/out/ri_base_meta.json"); F, K = meta["F"], meta["target"]["ORIG"]
    eo = load("results_ri_base/out/ri_base_E_ONLY.json")
    am = lambda d, q: int(np.argmax(d[q])); gold = lambda q: P[q]["answer"]
    test = list(load("results_p12mm_keep_s0/out/p12mm_keep_s0_test.json").keys()); Fs = set(F)
    NAT = [q for q in F if K[q] != gold(q)]
    S = {"NAT": NAT,
         "NAT_EG": [q for q in NAT if am(eo, q) == gold(q)],
         "NAT_IMG": [q for q in NAT if P[q].get("image")],
         "FC": [q for q in F if K[q] == gold(q)],
         "OUT": [q for q in test if q not in Fs]}
    R = {"n": {k: len(v) for k, v in S.items()}}
    print("n:", R["n"])
    for rd, seeds in SEEDS.items():
        R[rd] = {}
        files = {arm: [load(f"results_p12{rd}_{arm}_s{s}/**/p12{rd}_{arm}_s{s}_test.json") for s in seeds] for arm in ("keep", "remove", "corrupt")}
        acc = {arm: {q: np.mean([am(d, q) == gold(q) for d in ds]) for q in test} for arm, ds in files.items()}
        fol = {arm: {q: np.mean([am(d, q) == K[q] for d in ds]) for q in F} for arm, ds in files.items()}
        for sname, qs in S.items():
            sk = [P[q]["skill"] for q in qs]; R[rd][sname] = {}
            for arm in ("keep", "remove", "corrupt"):
                e = {"acc": 100 * float(np.mean([acc[arm][q] for q in qs]))}
                if sname != "OUT": e["follow_stated"] = 100 * float(np.mean([fol[arm][q] for q in qs]))
                R[rd][sname][arm] = e
            for arm in ("remove", "corrupt"):
                d = np.array([acc[arm][q] - acc["keep"][q] for q in qs], float)
                R[rd][sname][f"acc_delta_{arm}"] = {"delta": 100 * float(d.mean()), "ci": cl_boot(d, sk), "p": cl_perm(d, sk)}
                if sname != "OUT":
                    f = np.array([fol[arm][q] - fol["keep"][q] for q in qs], float)
                    R[rd][sname][f"follow_delta_{arm}"] = {"delta": 100 * float(f.mean()), "ci": cl_boot(f, sk), "p": cl_perm(f, sk)}
        h = R[rd]["NAT"]["acc_delta_corrupt"]; R[rd]["H13a"] = label(h["delta"], h["ci"], h["p"])
        print(rd, "H13a:", R[rd]["H13a"], round(h["delta"], 2), [round(x, 2) for x in h["ci"]], "p", h["p"])
        for sname in S:
            print(f"  {sname}:", {arm: {k: round(v, 1) for k, v in R[rd][sname][arm].items()} for arm in ("keep", "remove", "corrupt")},
                  "Δacc corrupt", round(R[rd][sname]["acc_delta_corrupt"]["delta"], 2), [round(x, 2) for x in R[rd][sname]["acc_delta_corrupt"]["ci"]])
    json.dump(R, open(os.path.join(HERE, "results", "p13a_results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
