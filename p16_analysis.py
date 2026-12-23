"""PLAN_v16 (H16), frozen before running on test: a question-only override rule vs the reliability-trained reader.
   python3 p16_analysis.py --problems data_sqa/problems.json            -> results/p16_results.json   (test, run once)
   python3 p16_analysis.py --problems data_sqa/problems.json --dry      -> scratch output, evaluates on val (code check)
Rule, per IAP20 seed s: on a question whose released base rationale states exactly one option K, answer IAP20_s's top
option if it differs from K and p_s(top) - p_s(K) >= tau_s; otherwise answer K. tau_s is chosen on val (released val
rationales) to maximise accuracy on val-F; ties go to the larger tau. No test data are used to choose tau."""
import argparse, json, os
import numpy as np
import rationale_interventions as RI
from battery_analysis import cl_boot, cl_perm
from p15b_analysis import preds, HERE

GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999]


def stated(P, qs, texts):
    out = {}
    for q, t in zip(qs, texts):
        p = RI.split_mmcot(P, q, t if t.startswith("Solution") else "Solution: " + t)
        if p is not None: out[q] = p[2]
    return out


def rule(prob, K, tau):
    v = np.array(prob); top = int(np.argmax(v))
    return top if top != K and v[top] - v[K] >= tau else K


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--problems"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    P = json.load(open(a.problems)); sp = json.load(open(os.path.join(HERE, "data_sqa", "pid_splits.json"))); gold = lambda q: P[q]["answer"]
    R_ = lambda f: json.load(open(os.path.join(HERE, "data_sqa", "mmcot_base_rationale", f)))["preds"]
    Kv = stated(P, sp["val"], R_("predictions_ans_eval.json")); Kt = stated(P, sp["test"], R_("predictions_ans_test.json"))
    ev, Kev = ("val", Kv) if a.dry else ("test", Kt)
    iap = {s: {n: json.load(open(f"{HERE}/results_p10_base_s{s}/out/iap20_base_s{s}_{n}.json")) for n in ("val", ev)} for s in (0, 1, 2)}
    R = {"eval_split": ev, "n_val_F": len(Kv), "n_val_NAT": sum(Kv[q] != gold(q) for q in Kv), "tau": {}, "val_acc_by_tau": {}}
    rp = {}
    for s in (0, 1, 2):
        accs = [np.mean([rule(iap[s]["val"][q], Kv[q], t) == gold(q) for q in Kv]) for t in GRID]
        best = max(accs); tau = max(t for t, x in zip(GRID, accs) if x == best)
        R["tau"][s] = tau; R["val_acc_by_tau"][s] = dict(zip(map(str, GRID), [100 * x for x in accs]))
        rp[s] = {q: rule(iap[s][ev][q], Kev[q], tau) for q in Kev}
    F = sorted(Kev); NAT = [q for q in F if Kev[q] != gold(q)]; FC = [q for q in F if Kev[q] == gold(q)]
    SETS = {"F": F, "NAT": NAT, "FC": FC}
    ruleacc = lambda q: np.mean([rp[s][q] == gold(q) for s in (0, 1, 2)])
    iapacc = lambda q: np.mean([int(np.argmax(iap[s][ev][q])) == gold(q) for s in (0, 1, 2)])
    if a.dry:
        rn = [{q: int(np.argmax(v)) for q, v in json.load(open(f"{HERE}/results_p15_rnat_s{s}/out/p15_Rnat_s{s}_val.json")).items()} for s in (0, 1)]
        kp = [{q: int(np.argmax(v)) for q, v in json.load(open(f"{HERE}/results_p12mm_keep_s{s}/out/p12mm_keep_s{s}_val.json")).items()} for s in (0, 1)] \
            if os.path.exists(f"{HERE}/results_p12mm_keep_s0/out/p12mm_keep_s0_val.json") else rn
    else:
        rn = preds("p15_Rnat_s{}"); kp = preds("p12mm_keep_s{}")
    acc2 = lambda S, q: np.mean([s[q] == gold(q) for s in S])
    arms = {"rule": ruleacc, "IAP20": iapacc, "Rnat": lambda q: acc2(rn, q), "keep": lambda q: acc2(kp, q)}
    R["acc"] = {k: {n: 100 * float(np.mean([f(q) for q in qs])) for n, qs in SETS.items()} for k, f in arms.items()}
    R["override_rate"] = {n: 100 * float(np.mean([np.mean([rp[s][q] != Kev[q] for s in (0, 1, 2)]) for q in qs])) for n, qs in SETS.items()}
    def contrast(x, y, qs):
        d = np.array([arms[x](q) - arms[y](q) for q in qs]); sk = [P[q]["skill"] for q in qs]
        return {"delta": 100 * float(d.mean()), "ci": cl_boot(d, sk), "p": cl_perm(d, sk)}
    R["contrasts"] = {f"{x}_minus_{y}": {n: contrast(x, y, qs) for n, qs in SETS.items()}
                      for x, y in (("rule", "Rnat"), ("rule", "IAP20"), ("rule", "keep"))}
    # ALL (secondary): non-F questions have no stated answer, so the rule answers with IAP20_s there
    ALL = sp[ev]; nonF = [q for q in ALL if q not in Kev]
    allrule = lambda q: ruleacc(q) if q in Kev else iapacc(q)
    rn_all = rn if a.dry else preds("p15_Rnat_s{}")
    d = np.array([allrule(q) - acc2(rn_all, q) for q in ALL]); sk = [P[q]["skill"] for q in ALL]
    R["ALL"] = {"n": len(ALL), "n_nonF": len(nonF), "rule": 100 * float(np.mean([allrule(q) for q in ALL])),
                "Rnat": 100 * float(np.mean([acc2(rn_all, q) for q in ALL])), "rule_minus_Rnat": {"delta": 100 * float(d.mean()), "ci": cl_boot(d, sk)}}
    c = R["contrasts"]["rule_minus_Rnat"]["F"]
    R["H16"] = "rule beats trained reader" if c["ci"][0] > 0 else "trained reader beats rule" if c["ci"][1] < 0 else "no detectable difference"
    out = os.path.join(os.environ.get("P16_DRY_DIR", "/private/tmp"), "p16_dry.json") if a.dry else os.path.join(HERE, "results", "p16_results.json")
    json.dump(R, open(out, "w"), indent=1, default=float)
    if a.dry:  # code check only: no accuracies or contrasts are shown before the predictions are committed
        print("DRY OK", {k: R[k] for k in ("eval_split", "n_val_F", "n_val_NAT", "tau")}, "sets", {n: len(v) for n, v in SETS.items()}, "ALL", R["ALL"]["n"], R["ALL"]["n_nonF"]); return
    print(json.dumps({k: R[k] for k in ("eval_split", "n_val_F", "n_val_NAT", "tau", "acc", "override_rate", "H16")}, indent=1, default=float))
    print(json.dumps(R["contrasts"], indent=1, default=float)); print(json.dumps(R["ALL"], indent=1, default=float))


if __name__ == "__main__":
    main()
