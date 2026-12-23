"""PLAN_v17 (M3CoT replication) analysis, frozen in amendment 2 before any stage-2 run; run once on test.
   python3 p17_analysis.py --problems M3COT_P_JSON                 -> results/p17_results.json (test, run once)
   python3 p17_analysis.py --problems M3COT_P_JSON --dry           -> code check on val with stand-in arms; prints counts only
M3COT_P_JSON = {"P": ..., "S": ...} built by phase17.load (same records as on Kaggle).
Sets: K = stated option of the full stage-1 rationale (phase17.stated). F = K defined; NAT = K wrong; FC = K right.
Arms keep / Rnat / Rfix: seeds 0, 1, per-question accuracy averaged over seeds. IAP17 = direct-answer model, seeds 0, 1.
H17d (primary): E = Rnat - Rfix on NAT. H17b: Rnat - keep on NAT. H17c: fallback residual of Rnat on NAT (PLAN_v15 Part C
labels). H17r: PLAN_v16 rule per IAP17 seed (tau_s chosen on val-F, ties to larger tau), averaged over the two seeds;
rule - Rnat on F."""
import argparse, glob, json, os
import numpy as np
import phase17 as PH
from battery_analysis import cl_boot, cl_perm

HERE = os.path.dirname(os.path.abspath(__file__))
GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999]
SEEDS = (0, 1)


def probs(tag, name):
    out = []
    for s in SEEDS:
        h = sorted(glob.glob(os.path.join(HERE, "results*", "**", f"{tag.format(s)}_{name}.json"), recursive=True))
        if len(h) != 1: raise FileNotFoundError((tag, s, name, h))
        out.append(json.load(open(h[0])))
    return out


def rule(prob, K, tau):
    v = np.array(prob); top = int(np.argmax(v))
    return top if top != K and v[top] - v[K] >= tau else K


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--problems", required=True); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    D = json.load(open(a.problems)); P, S = D["P"], D["S"]; gold = lambda q: P[q]["answer"]
    full = json.load(open(os.path.join(HERE, "results_p17s1_full", "p17s1_full_rationales.json")))
    ev = "val" if a.dry else "test"
    Kof = lambda qs: {q: st[2] for q in qs for st in [PH.stated(P, q, full[q])] if st is not None}
    Kv, Ke = Kof(S["val"]), Kof(S[ev])
    iapP = {n: [{q: v for q, v in d.items()} for d in probs("p17iap_s{}", n)] for n in ("val", ev)}
    iap = {n: [{q: int(np.argmax(v)) for q, v in d.items()} for d in iapP[n]] for n in iapP}
    if a.dry:   # stand-in arms (code check only): IAP17 val predictions play every reader
        arms = {k: iap["val"] for k in ("keep", "Rnat", "Rfix")}; blank = {k: iap["val"] for k in ("Rnat", "Rfix")}
    else:
        arms = {k: [{q: int(np.argmax(v)) for q, v in d.items()} for d in probs(f"p17_{k}_s{{}}", "test")] for k in ("keep", "Rnat", "Rfix")}
        blank = {k: [{q: int(np.argmax(v)) for q, v in d.items()} for d in probs(f"p17_{k}_s{{}}", "test_IMG_blank")] for k in ("Rnat", "Rfix")}
    ALL = list(S[ev]); F = sorted(Ke); NAT = [q for q in F if Ke[q] != gold(q)]; FC = [q for q in F if Ke[q] == gold(q)]
    for d in [x for A in list(arms.values()) + list(blank.values()) for x in A] + iap[ev]: assert set(ALL) <= set(d), "missing predictions"
    SETS = {"NAT": NAT, "FC": FC, "F": F, "ALL": ALL}
    acc = lambda A, q: np.mean([s[q] == gold(q) for s in A]); fol = lambda A, q: np.mean([s[q] == Ke[q] for s in A])
    sk = lambda qs: [P[q]["skill"] for q in qs]
    R = {"eval_split": ev, "sets_n": {k: len(v) for k, v in SETS.items()}, "acc": {}, "follow_NAT": {}, "contrasts": {}}
    for k, A in arms.items():
        R["acc"][k] = {n: 100 * float(np.mean([acc(A, q) for q in qs])) for n, qs in SETS.items()}
        R["follow_NAT"][k] = 100 * float(np.mean([fol(A, q) for q in NAT]))
    for k, A in blank.items(): R["acc"][k + "_IMG_blank"] = {"NAT": 100 * float(np.mean([acc(A, q) for q in NAT]))}
    R["acc"]["IAP17"] = {n: 100 * float(np.mean([acc(iap[ev], q) for q in qs])) for n, qs in SETS.items()}

    def contrast(fx, fy, qs):
        d = np.array([fx(q) - fy(q) for q in qs])
        return {"delta": 100 * float(d.mean()), "ci": cl_boot(d, sk(qs)), "p": cl_perm(d, sk(qs))}
    A_ = lambda k: (lambda q: acc(arms[k], q))
    for name, (x, y) in {"exposure_Rnat_minus_Rfix": ("Rnat", "Rfix"), "Rnat_minus_keep": ("Rnat", "keep"),
                         "Rfix_minus_keep": ("Rfix", "keep")}.items():
        R["contrasts"][name] = {n: contrast(A_(x), A_(y), SETS[n]) for n in ("NAT", "FC", "F", "ALL")}

    # H17c: fallback residual (PLAN_v15 Part C), IAP17 reference = mean correctness over the two IAP17 seeds
    pi = {q: np.mean([d[q] == gold(q) for d in iap[ev]]) for q in NAT}
    maj = {q: max(set(d[q] for d in iap[ev]), key=[d[q] for d in iap[ev]].count) for q in NAT}
    R["fallback_NAT"] = {}
    for k, A in arms.items():
        dep = np.array([np.mean([s[q] != Ke[q] for s in A]) for q in NAT]); cor = np.array([acc(A, q) for q in NAT])
        res = cor - dep * np.array([pi[q] for q in NAT]); ci = cl_boot(res, sk(NAT)); n_dep = float(dep.sum())
        lab = ("too few departures" if n_dep < 10 else "exceeds fallback" if ci[0] > 0 else "below fallback" if ci[1] < 0
               else "fallback explains")
        agree = [s[q] == maj[q] for s in A for q in NAT if s[q] != Ke[q]]
        R["fallback_NAT"][k] = {"observed_acc": 100 * float(cor.mean()), "predicted_acc": 100 * float((dep * np.array([pi[q] for q in NAT])).mean()),
                                "residual": 100 * float(res.mean()), "ci": [float(c) for c in ci], "departure_rate": 100 * float(dep.mean()),
                                "departures_expected_n": n_dep, "dep_agree_with_IAP17_majority": 100 * float(np.mean(agree)) if agree else None,
                                "label": lab}

    # H17r: PLAN_v16 rule, per IAP17 seed, tau_s on val-F
    R["tau"] = {}; R["val_acc_by_tau"] = {}; rp = {}
    for s in SEEDS:
        accs = [np.mean([rule(iapP["val"][s][q], Kv[q], t) == gold(q) for q in Kv]) for t in GRID]
        best = max(accs); tau = max(t for t, x in zip(GRID, accs) if x == best)
        R["tau"][s] = tau; R["val_acc_by_tau"][s] = dict(zip(map(str, GRID), [100 * x for x in accs]))
        rp[s] = {q: rule(iapP[ev][s][q], Ke[q], tau) for q in F}
    ruleacc = lambda q: np.mean([rp[s][q] == gold(q) for s in SEEDS])
    iapacc = lambda q: acc(iap[ev], q)
    R["acc"]["rule"] = {n: 100 * float(np.mean([ruleacc(q) for q in qs])) for n, qs in SETS.items() if n != "ALL"}
    R["override_rate"] = {n: 100 * float(np.mean([np.mean([rp[s][q] != Ke[q] for s in SEEDS]) for q in qs])) for n, qs in SETS.items() if n != "ALL"}
    R["contrasts"]["rule_minus_Rnat"] = {n: contrast(ruleacc, A_("Rnat"), SETS[n]) for n in ("F", "NAT", "FC")}
    R["contrasts"]["rule_minus_IAP17"] = {n: contrast(ruleacc, iapacc, SETS[n]) for n in ("F", "NAT", "FC")}
    allrule = lambda q: ruleacc(q) if q in Ke else iapacc(q)
    R["contrasts"]["rule_minus_Rnat"]["ALL"] = contrast(allrule, A_("Rnat"), ALL)

    E = R["contrasts"]["exposure_Rnat_minus_Rfix"]["NAT"]; B = R["contrasts"]["Rnat_minus_keep"]["NAT"]
    r_ = R["contrasts"]["rule_minus_Rnat"]["F"]
    R["H17d"] = ("exposure drives recovery" if E["ci"][0] > 0 and E["delta"] >= 5 else
                 "small effect only" if E["ci"][0] > 0 else "no exposure effect")
    R["H17b"] = "recovers" if B["ci"][0] > 0 else "does not recover"
    R["H17c"] = R["fallback_NAT"]["Rnat"]["label"]
    R["H17r"] = ("rule beats trained reader" if r_["ci"][0] > 0 else "trained reader beats rule" if r_["ci"][1] < 0
                 else "no detectable difference")
    out = os.path.join(os.environ.get("P17_DRY_DIR", "/private/tmp"), "p17_dry.json") if a.dry else os.path.join(HERE, "results", "p17_results.json")
    json.dump(R, open(out, "w"), indent=1, default=float)
    if a.dry:   # code check only: counts and tau, no accuracies or contrasts
        print("DRY OK", {"eval_split": ev, "sets_n": R["sets_n"], "tau": R["tau"], "labels_computed": [R[h] is not None for h in ("H17d", "H17b", "H17c", "H17r")]})
        return
    print(json.dumps({k: R[k] for k in ("sets_n", "acc", "follow_NAT", "fallback_NAT", "tau", "override_rate", "H17d", "H17b", "H17c", "H17r")}, indent=1, default=float))
    print(json.dumps(R["contrasts"], indent=1, default=float))


if __name__ == "__main__":
    main()
