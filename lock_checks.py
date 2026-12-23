"""Lock checks for submission v1 (existing raw outputs only; no model runs).
Skill-clustered 95% CIs and cluster permutation p-values for the Part I and Part II headline numbers, so that every
headline interval in the submission uses the same (clustered) policy.
   python3 lock_checks.py --problems problems.json --splits pid_splits.json --name_map name_map.json
Writes results/lock_checks.json."""
import argparse, glob, json, os
import numpy as np
import mmcot_mismatch as M
from battery_analysis import cl_boot, cl_perm
from phase7 import aurc
from sc_analysis import paired_aurc_ci

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    for k in ("problems", "splits", "name_map"): ap.add_argument("--" + k)
    a = ap.parse_args()
    P = json.load(open(a.problems)); te = json.load(open(a.splits))["test"]
    pred = lambda n: json.load(open(os.path.join(HERE, "results", "out", f"preds_{n}.json")))["preds"]
    c = lambda n, qs: np.array([M.extract(pred(n)[q]) == M.gold_letter(P, q) for q in qs], float)
    R = {"train_truncation_rate": json.load(open(os.path.join(HERE, "results", "out", "truncation_stats.json")))["train_trunc_rate"]}
    img = [q for q in te if q in set(json.load(open(a.name_map)))]
    tests = {"H1 gold lecture + generated solution": ("A_goldlec_gensol", "BASE", te),
             "H2a retrieved lecture": ("B_retrieved", "BASE", te),
             "H2b relevant vs other-subject lecture": ("B_retrieved", "B_othersubj", te),
             "H2c relevant vs shuffled lecture": ("B_retrieved", "B_shuffled", te),
             "oracle gold solution, no lecture": ("A_nolec_goldsol", "BASE", te),
             "image blank (image questions)": ("IMG_blank", "BASE", img),
             "image swap (image questions)": ("IMG_swap", "BASE", img),
             "H5 C2 vs C0": ("C2_generated_s0__BASE", "C0_trainformat_s0__BASE", te)}
    R["partI"] = {}
    for name, (x, y, qs) in tests.items():
        d = c(x, qs) - c(y, qs); sk = [P[q]["skill"] for q in qs]
        R["partI"][name] = {"n": len(qs), "delta": 100 * d.mean(), "ci_skill": cl_boot(d, sk), "p_cluster_perm": cl_perm(d, sk)}
        r = R["partI"][name]; print(f"{name:42s} n={r['n']:4d} Δ {r['delta']:+6.2f}  skill CI {[round(v, 2) for v in r['ci_skill']]}  p_perm {r['p_cluster_perm']:.3g}")
    # Part II Q4: rationale-marginal score vs B's own confidence (same answers aB), skill-clustered CI of the AURC difference
    ld = lambda pat: json.load(open(glob.glob(os.path.join(HERE, pat), recursive=True)[0]))
    pB = ld("results_sprintB/**/op_B_test_greedy.json"); ps = [ld(f"results_sprintA/**/op_B_test_s{k}.json") for k in range(3)]
    aB = {q: int(np.argmax(pB[q])) for q in te}; cc = np.array([aB[q] == P[q]["answer"] for q in te], float)
    pm = [(pB[q][aB[q]] + sum(s[q][aB[q]] for s in ps)) / 4 for q in te]; own = [pB[q][aB[q]] for q in te]
    R["partII_Q4"] = {"aurc_pm": aurc(cc, pm), "aurc_own": aurc(cc, own),
                      "diff_ci_skill": paired_aurc_ci(cc, pm, own, [P[q]["skill"] for q in te])}
    print("Part II Q4:", {k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v]) for k, v in R["partII_Q4"].items()})
    # Part IV: MM-CoT's own answers ranked by the blend's confidence vs by its own confidence (same answers)
    from iap_analysis import arr, mix, acc_at
    mt, it = ld("results_iap/**/mm_base_test.json"), ld("results_iap/**/iap_test.json")
    a4 = {q: int(np.argmax(mt[q])) for q in te}; c4 = np.array([a4[q] == P[q]["answer"] for q in te], float)
    px = mix(arr(mt, te), arr(it, te), 0.7); bl = [px[i][a4[q]] for i, q in enumerate(te)]; ow = [mt[q][a4[q]] for q in te]
    R["partIV_abstention"] = {"aurc_blend_rank": aurc(c4, bl), "aurc_own": aurc(c4, ow),
                              "acc80_blend_rank": acc_at(c4.astype(bool), np.array(bl), 0.8), "acc80_own": acc_at(c4.astype(bool), np.array(ow), 0.8),
                              "diff_ci_skill": paired_aurc_ci(c4, bl, ow, [P[q]["skill"] for q in te])}
    print("Part IV abstention:", {k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v]) for k, v in R["partIV_abstention"].items()})
    json.dump(R, open(os.path.join(HERE, "results", "lock_checks.json"), "w"), indent=1, default=float)
    print("train truncation rate:", round(R["train_truncation_rate"], 4), "| wrote results/lock_checks.json")


if __name__ == "__main__":
    main()
