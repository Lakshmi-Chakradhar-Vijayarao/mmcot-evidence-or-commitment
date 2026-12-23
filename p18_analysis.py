"""PLAN_v18 (M3CoT training wrong-share dose) analysis, frozen before any PLAN_v18 run; run once on test.
   python3 p18_analysis.py --problems M3COT_P_JSON          -> results/p18_results.json (test, run once)
   python3 p18_analysis.py --problems M3COT_P_JSON --dry    -> code check on val with stand-in arms; prints counts only
Arms (wrong share among training rationales stating one option): Rfix 0% and Rnat 56.7% (PLAN_v17 outputs, unchanged),
D19 19.0% and D38 38.0% (PLAN_v18). Seeds 0, 1; per-question accuracy averaged over seeds. Sets as PLAN_v17 (F, NAT, FC).
Question-only frontier: the PLAN_v16 rule on IAP17 probabilities (per IAP17 seed), tau on a fine grid. For each arm and
IAP17 seed, tau is the grid value whose rule FC accuracy is closest to the arm's FC accuracy (ties: smaller tau).
Frontier residual = arm NAT accuracy - matched-rule NAT accuracy (rule averaged over the two IAP17 seeds)."""
import argparse, json, os
import numpy as np
import phase17 as PH
from battery_analysis import cl_boot, cl_perm
from p17_analysis import probs, rule, SEEDS

HERE = os.path.dirname(os.path.abspath(__file__))
FINE = [round(x, 3) for x in np.linspace(0, 1, 1001)]
ORDER = ["Rfix", "D19", "D38", "Rnat"]   # increasing wrong share: 0, 19.0, 38.0, 56.7


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--problems", required=True); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    D = json.load(open(a.problems)); P, S = D["P"], D["S"]; gold = lambda q: P[q]["answer"]
    full = json.load(open(os.path.join(HERE, "results_p17s1_full", "p17s1_full_rationales.json")))
    ev = "val" if a.dry else "test"
    Ke = {q: st[2] for q in S[ev] for st in [PH.stated(P, q, full[q])] if st is not None}
    iapP = [{q: v for q, v in d.items()} for d in probs("p17iap_s{}", ev)]
    iap = [{q: int(np.argmax(v)) for q, v in d.items()} for d in iapP]
    if a.dry:   # stand-in arms (code check only): IAP17 predictions play every reader
        arms = {k: iap for k in ORDER}
    else:
        arms = {k: [{q: int(np.argmax(v)) for q, v in d.items()} for d in probs(f"p17_{k}_s{{}}", "test")] for k in ORDER}
    F = sorted(Ke); NAT = [q for q in F if Ke[q] != gold(q)]; FC = [q for q in F if Ke[q] == gold(q)]
    for d in [x for A in arms.values() for x in A] + iap: assert set(S[ev]) <= set(d), "missing predictions"
    SETS = {"NAT": NAT, "FC": FC, "F": F}
    sk = lambda qs: [P[q]["skill"] for q in qs]
    acc = lambda A, q: np.mean([s[q] == gold(q) for s in A]); dep = lambda A, q: np.mean([s[q] != Ke[q] for s in A])
    m = lambda f, qs: 100 * float(np.mean([f(q) for q in qs]))
    R = {"eval_split": ev, "sets_n": {k: len(v) for k, v in SETS.items()}, "acc": {}, "departure": {}, "selectivity": {},
         "agree_IAP17": {}, "contrasts": {}, "frontier": {}}
    for k, A in arms.items():
        R["acc"][k] = {n: m(lambda q: acc(A, q), qs) for n, qs in SETS.items()}
        R["departure"][k] = {n: m(lambda q: dep(A, q), qs) for n, qs in (("NAT", NAT), ("FC", FC))}
        R["selectivity"][k] = R["departure"][k]["NAT"] / R["departure"][k]["FC"] if R["departure"][k]["FC"] > 0 else None
        R["agree_IAP17"][k] = m(lambda q: np.mean([s[q] == i[q] for s, i in zip(A, iap)]), F)
    R["acc"]["IAP17"] = {n: m(lambda q: acc(iap, q), qs) for n, qs in SETS.items()}

    def contrast(fx, fy, qs):
        d = np.array([fx(q) - fy(q) for q in qs])
        return {"delta": 100 * float(d.mean()), "ci": cl_boot(d, sk(qs)), "p": cl_perm(d, sk(qs))}
    A_ = lambda k: (lambda q: acc(arms[k], q))
    for x, y in (("D19", "Rnat"), ("D38", "Rnat"), ("D19", "D38"), ("D19", "Rfix"), ("D38", "Rfix")):
        R["contrasts"][f"{x}_minus_{y}"] = {n: contrast(A_(x), A_(y), SETS[n]) for n in ("NAT", "FC", "F")}

    # question-only frontier: rule FC / NAT accuracy per IAP17 seed over the fine tau grid
    curve = {}
    for s in SEEDS:
        rp = {t: {q: rule(iapP[s][q], Ke[q], t) for q in F} for t in FINE}
        curve[s] = {t: (100 * np.mean([rp[t][q] == gold(q) for q in FC]), rp[t]) for t in FINE}
    for k in ORDER:
        fc = R["acc"][k]["FC"]; tau = {}; pred = {}
        for s in SEEDS:
            tau[s] = min(FINE, key=lambda t: (abs(curve[s][t][0] - fc), t)); pred[s] = curve[s][tau[s]][1]
        ra = lambda q: np.mean([pred[s][q] == gold(q) for s in SEEDS])
        res = contrast(A_(k), ra, NAT)
        lab = "above frontier" if res["ci"][0] > 0 else "below frontier" if res["ci"][1] < 0 else "on frontier"
        R["frontier"][k] = {"tau": tau, "rule_FC": m(ra, FC), "arm_FC": fc, "FC_match_gap": fc - m(ra, FC),
                            "rule_NAT": m(ra, NAT), "residual_NAT": res, "label": lab}

    # H18a: the dose sets the operating point (D19 vs Rnat: FC up, NAT down) and the order is monotone in the means
    c = R["contrasts"]["D19_minus_Rnat"]
    mono = all(R["acc"][ORDER[i]]["FC"] > R["acc"][ORDER[i + 1]]["FC"] and R["acc"][ORDER[i]]["NAT"] < R["acc"][ORDER[i + 1]]["NAT"]
               for i in range(3))
    R["H18a"] = ("dose sets operating point" if c["FC"]["ci"][0] > 0 and c["NAT"]["ci"][1] < 0 else
                 "flat (kill)" if c["FC"]["ci"][0] <= 0 and c["NAT"]["ci"][1] >= 0 else "partial")
    R["H18a_monotone_means"] = mono
    R["H18b"] = {k: R["frontier"][k]["label"] for k in ("D19", "D38")}
    out = os.path.join(os.environ.get("P18_DRY_DIR", "/private/tmp"), "p18_dry.json") if a.dry else os.path.join(HERE, "results", "p18_results.json")
    json.dump(R, open(out, "w"), indent=1, default=float)
    if a.dry:   # code check only: counts, frontier taus and match gaps, no accuracies or contrasts
        print("DRY OK", {"eval_split": ev, "sets_n": R["sets_n"], "tau": {k: R["frontier"][k]["tau"] for k in ORDER},
                         "FC_match_gap": {k: round(R["frontier"][k]["FC_match_gap"], 2) for k in ORDER},
                         "labels_computed": [R["H18a"] is not None, len(R["H18b"]) == 2]})
        return
    print(json.dumps({k: R[k] for k in ("sets_n", "acc", "departure", "selectivity", "agree_IAP17", "H18a", "H18a_monotone_means", "H18b")}, indent=1, default=float))
    print(json.dumps({"frontier": R["frontier"], "contrasts": R["contrasts"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
