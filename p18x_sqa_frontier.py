"""EXPLORATORY (12-13 Dec, after PLAN_v18): the question-only frontier on ScienceQA. Existing outputs only, no GPU.
Committed before it was run; run once.
   python3 p18x_sqa_frontier.py --problems data_sqa/problems.json  -> results/p18x_sqa_frontier.json

Question. On M3CoT (PLAN_v18) every reader sits on or below the question-only frontier, and that frontier's NAT/FC
departure ratio is about 1.7. Does the ScienceQA reader trained on natural wrong rationales (Rnat, 18.9% wrong) also
sit on ScienceQA's own question-only frontier, and is that frontier far more selective (ratio near Rnat's 7.7)?

Definitions follow PLAN_v16 / PLAN_v18 exactly:
- K = option stated by the released MM-CoT base test rationale (p16_analysis.stated); F, NAT (K wrong), FC (K right).
- Frontier: the PLAN_v16 rule on IAP20 test probabilities (seeds 0, 1, 2), tau on a 0..1 grid (step 0.001). For each arm
  and IAP20 seed, tau = grid value whose rule FC accuracy is closest to the arm's FC (ties: smaller tau). Residual =
  arm NAT - matched rule NAT (rule averaged over the 3 seeds); skill-clustered bootstrap CI and sign-flip p.
- Arms (seeds 0, 1; per-question mean): keep (PLAN_v12), R0 (0%), Rfix (0%, corrected), Rhalf (11.1%), Rnat (18.9%).
- Labels: "above frontier" (CI lower > 0), "below frontier" (CI upper < 0), "on frontier" otherwise.

Expectation written before running:
- Rnat "on frontier" or "below frontier" (F-40: the val-tuned rule beat Rnat on F by +3.0). "above frontier" would mean
  the ScienceQA reader uses signal beyond question-only knowledge, and that M3CoT is the exception.
- Frontier departure ratio NAT/FC at Rnat's matched tau >= 5 (ScienceQA's question-only model is much stronger:
  IAP20 F 88.1 vs IAP17 47.2). If it is < 3, the cross-dataset selectivity gap is not explained by the frontier.
"""
import argparse, json, os
import numpy as np
from battery_analysis import cl_boot, cl_perm
from p15b_analysis import preds, HERE
from p16_analysis import stated, rule

FINE = [round(x, 3) for x in np.linspace(0, 1, 1001)]
SEEDS = (0, 1, 2)
ARMS = {"keep": "p12mm_keep_s{}", "R0": "p15_R0_s{}", "Rfix": "p15_Rfix_s{}", "Rhalf": "p15_Rhalf_s{}", "Rnat": "p15_Rnat_s{}"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--problems", required=True); a = ap.parse_args()
    P = json.load(open(a.problems)); sp = json.load(open(os.path.join(HERE, "data_sqa", "pid_splits.json"))); gold = lambda q: P[q]["answer"]
    Kt = stated(P, sp["test"], json.load(open(os.path.join(HERE, "data_sqa", "mmcot_base_rationale", "predictions_ans_test.json")))["preds"])
    iap = {s: json.load(open(f"{HERE}/results_p10_base_s{s}/out/iap20_base_s{s}_test.json")) for s in SEEDS}
    F = sorted(Kt); NAT = [q for q in F if Kt[q] != gold(q)]; FC = [q for q in F if Kt[q] == gold(q)]
    arms = {k: preds(t) for k, t in ARMS.items()}
    sk = lambda qs: [P[q]["skill"] for q in qs]
    m = lambda f, qs: 100 * float(np.mean([f(q) for q in qs]))
    acc = lambda A, q: np.mean([s[q] == gold(q) for s in A]); dep = lambda A, q: np.mean([s[q] != Kt[q] for s in A])
    R = {"sets_n": {"F": len(F), "NAT": len(NAT), "FC": len(FC)}, "acc": {}, "departure": {}, "ratio": {}, "frontier": {}, "frontier_curve": {}}
    R["acc"]["IAP20"] = {n: m(lambda q: np.mean([int(np.argmax(iap[s][q])) == gold(q) for s in SEEDS]), qs) for n, qs in (("NAT", NAT), ("FC", FC), ("F", F))}
    for k, A in arms.items():
        R["acc"][k] = {n: m(lambda q: acc(A, q), qs) for n, qs in (("NAT", NAT), ("FC", FC), ("F", F))}
        R["departure"][k] = {n: m(lambda q: dep(A, q), qs) for n, qs in (("NAT", NAT), ("FC", FC))}
        R["ratio"][k] = R["departure"][k]["NAT"] / R["departure"][k]["FC"] if R["departure"][k]["FC"] > 0 else None
    rp = {s: {t: {q: rule(iap[s][q], Kt[q], t) for q in F} for t in FINE} for s in SEEDS}
    fcacc = {s: {t: 100 * np.mean([rp[s][t][q] == gold(q) for q in FC]) for t in FINE} for s in SEEDS}
    for t in (0.0, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99):   # descriptive frontier (mean over seeds)
        dN = m(lambda q: np.mean([rp[s][t][q] != Kt[q] for s in SEEDS]), NAT); dF = m(lambda q: np.mean([rp[s][t][q] != Kt[q] for s in SEEDS]), FC)
        R["frontier_curve"][str(t)] = {"dep_NAT": dN, "dep_FC": dF, "ratio": dN / dF if dF > 0 else None,
                                       "NAT": m(lambda q: np.mean([rp[s][t][q] == gold(q) for s in SEEDS]), NAT),
                                       "FC": m(lambda q: np.mean([rp[s][t][q] == gold(q) for s in SEEDS]), FC)}
    for k, A in arms.items():
        fc = R["acc"][k]["FC"]; tau = {s: min(FINE, key=lambda t: (abs(fcacc[s][t] - fc), t)) for s in SEEDS}
        ra = lambda q: np.mean([rp[s][tau[s]][q] == gold(q) for s in SEEDS])
        rd = lambda q: np.mean([rp[s][tau[s]][q] != Kt[q] for s in SEEDS])
        d = np.array([acc(A, q) - ra(q) for q in NAT]); ci = cl_boot(d, sk(NAT))
        dN, dF = m(rd, NAT), m(rd, FC)
        R["frontier"][k] = {"tau": tau, "arm_FC": fc, "rule_FC": m(ra, FC), "FC_match_gap": fc - m(ra, FC),
                            "rule_NAT": m(ra, NAT), "arm_NAT": R["acc"][k]["NAT"],
                            "residual_NAT": {"delta": 100 * float(d.mean()), "ci": ci, "p": cl_perm(d, sk(NAT))},
                            "rule_ratio": dN / dF if dF > 0 else None,
                            "label": "above frontier" if ci[0] > 0 else "below frontier" if ci[1] < 0 else "on frontier"}
    json.dump(R, open(os.path.join(HERE, "results", "p18x_sqa_frontier.json"), "w"), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    main()
