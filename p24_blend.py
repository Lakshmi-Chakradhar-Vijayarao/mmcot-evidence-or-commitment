"""PLAN_v24 (Paper 0): validation-tuned log-linear blend of keep with IAP17 on M3CoT; run once on test.
   python3 p24_blend.py --problems data_m3cot/m3cot_P.json          -> results/p24_results.json (test, run once)
   python3 p24_blend.py --problems data_m3cot/m3cot_P.json --dry    -> code check: val plays test; prints counts and w_s only
   P24_DRY_DIR=<dir> python3 p24_blend.py --problems ... --dry-full -> whole path on val (stats included); prints keys only
Procedure = ScienceQA H7.3 (iap_analysis.py): mix p ~ exp((1-w) log p_keep + w log p_IAP17), eps 1e-12; w on {0.0, ..., 1.0};
per seed pair s (keep_s with iap_s), w_s maximises val accuracy, ties to the smallest w; applied once to test; per-question
accuracy averaged over the two seed pairs. Sets as PLAN_v17: K = stated option of the full stage-1 rationale; NAT = K wrong,
FC = K right. Statistics: skill-clustered bootstrap CI and cluster sign-flip permutation (battery_analysis), paired item
bootstrap (10,000) and exact McNemar on the pooled seed-pair predictions. Verdict = PLAN_v24 §5."""
import argparse, glob, json, os
from math import comb
import numpy as np
import phase17 as PH
from battery_analysis import cl_boot, cl_perm
from iap_analysis import mix

HERE = os.path.dirname(os.path.abspath(__file__))
GRID = [round(0.1 * i, 1) for i in range(11)]
SEEDS = (0, 1)


def probs(tag, name):
    out = []
    for s in SEEDS:
        h = sorted(glob.glob(os.path.join(HERE, "results*", "**", f"{tag.format(s)}_{name}.json"), recursive=True))
        if len(h) != 1: raise FileNotFoundError((tag, s, name, h))
        out.append(json.load(open(h[0])))
    return out


def mcnemar_exact(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); return float(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n))


def item_boot(d, B=10000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d, float); n = len(d)
    m = d[rng.integers(0, n, size=(B, n))].mean(1)
    return [100 * float(np.percentile(m, 2.5)), 100 * float(np.percentile(m, 97.5))]


def verdict(delta, ci, p):
    if delta >= 1.0 and ci[0] > 0 and p <= 0.05: return "make"
    if ci[0] <= 0 <= ci[1] and abs(delta) < 0.5: return "kill"
    return "mixed"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--problems", required=True); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--dry-full", action="store_true", help="code check of the whole path with val as test; writes to P24_DRY_DIR, prints keys only")
    a = ap.parse_args()
    D = json.load(open(a.problems)); P, S = D["P"], D["S"]; gold = lambda q: P[q]["answer"]
    full = json.load(open(os.path.join(HERE, "results_p17s1_full", "p17s1_full_rationales.json")))
    ev = "val" if (a.dry or a.dry_full) else "test"
    Ke = {q: st[2] for q in S[ev] for st in [PH.stated(P, q, full[q])] if st is not None}
    keep = {n: probs("p17_keep_s{}", n) for n in ("val", ev)}
    iap = {n: probs("p17iap_s{}", n) for n in ("val", ev)}
    ALL = list(S[ev]); va = list(S["val"])
    NAT = [q for q in sorted(Ke) if Ke[q] != gold(q)]; FC = [q for q in sorted(Ke) if Ke[q] == gold(q)]
    for d in keep[ev] + iap[ev]: assert set(ALL) <= set(d), "missing test predictions"
    for d in keep["val"] + iap["val"]: assert set(va) <= set(d), "missing val predictions"

    R = {"eval_split": ev, "n": {"ALL": len(ALL), "NAT": len(NAT), "FC": len(FC)}, "w": {}, "val_acc_by_w": {}}
    pred = {"keep": [], "iap": [], "blend": []}
    for s in SEEDS:
        acc_w = {}
        for w in GRID:
            m = mix([np.asarray(keep["val"][s][q]) for q in va], [np.asarray(iap["val"][s][q]) for q in va], w)
            acc_w[w] = float(np.mean([int(np.argmax(p)) == gold(q) for p, q in zip(m, va)]))
        best = max(acc_w.values()); w_s = min(w for w in GRID if acc_w[w] == best)
        R["w"][s] = w_s; R["val_acc_by_w"][s] = {str(w): 100 * x for w, x in acc_w.items()}
        bm = mix([np.asarray(keep[ev][s][q]) for q in ALL], [np.asarray(iap[ev][s][q]) for q in ALL], w_s)
        pred["blend"].append({q: int(np.argmax(p)) for p, q in zip(bm, ALL)})
        pred["keep"].append({q: int(np.argmax(keep[ev][s][q])) for q in ALL})
        pred["iap"].append({q: int(np.argmax(iap[ev][s][q])) for q in ALL})
    if a.dry:   # code check only: counts and w_s (val quantities), no test-side accuracies
        print("DRY OK", {"eval_split": ev, "n": R["n"], "w": R["w"]}); return

    acc = lambda k, q: float(np.mean([p[q] == gold(q) for p in pred[k]]))
    sk = lambda qs: [P[q]["skill"] for q in qs]
    def contrast(x, y, qs):
        d = np.array([acc(x, q) - acc(y, q) for q in qs])
        return {"delta": 100 * float(d.mean()), "ci_cluster": [float(c) for c in cl_boot(d, sk(qs))], "p_perm": cl_perm(d, sk(qs)),
                "ci_item": item_boot(d)}
    SETS = {"ALL": ALL, "NAT": NAT, "FC": FC}
    R["acc"] = {k: {n: 100 * float(np.mean([acc(k, q) for q in qs])) for n, qs in SETS.items()} for k in pred}
    R["primary"] = contrast("blend", "keep", ALL)
    b = sum(pred["keep"][s][q] == gold(q) and pred["blend"][s][q] != gold(q) for s in SEEDS for q in ALL)   # broken
    c = sum(pred["keep"][s][q] != gold(q) and pred["blend"][s][q] == gold(q) for s in SEEDS for q in ALL)   # fixed
    R["primary"].update({"mcnemar_p_pooled": mcnemar_exact(b, c), "fixed_pooled": int(c), "broken_pooled": int(b)})
    R["secondary"] = {"a_blend_minus_iap_ALL": contrast("blend", "iap", ALL), "b_blend_minus_keep_NAT": contrast("blend", "keep", NAT),
                      "c_blend_minus_keep_FC": contrast("blend", "keep", FC),
                      "d_follow_NAT": {k: 100 * float(np.mean([np.mean([p[q] == Ke[q] for p in pred[k]]) for q in NAT])) for k in pred},
                      "e_fixed_broken_pooled": {"fixed": int(c), "broken": int(b)}}
    pr = R["primary"]; R["verdict"] = verdict(pr["delta"], pr["ci_cluster"], pr["p_perm"])
    R["w_equals_1_both"] = all(R["w"][s] == 1.0 for s in SEEDS)
    if R["w_equals_1_both"]: R["note"] = "on M3CoT the validation-tuned blend reduces to the rationale-free model (PLAN_v24 §5)"
    if a.dry_full:
        json.dump(R, open(os.path.join(os.environ["P24_DRY_DIR"], "p24_dry_full.json"), "w"), indent=1, default=float)
        print("DRY-FULL OK", sorted(R), sorted(R["secondary"]), "verdict computed:", R["verdict"] in ("make", "kill", "mixed")); return
    json.dump(R, open(os.path.join(HERE, "results", "p24_results.json"), "w"), indent=1, default=float)
    print(json.dumps({k: R[k] for k in ("n", "w", "acc", "primary", "verdict", "w_equals_1_both")}, indent=1, default=float))
    print(json.dumps(R["secondary"], indent=1, default=float))


if __name__ == "__main__":
    main()
