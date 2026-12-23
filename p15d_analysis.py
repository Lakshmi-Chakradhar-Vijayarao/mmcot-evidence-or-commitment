"""PLAN_v15 Part D (H15d), frozen before any run: does recovery come from seeing wrong stated answers, or from training
on the questions whose stage-1 rationale was wrong (W)?
   python3 p15d_analysis.py --problems data_sqa/problems.json [--out results/p15d_results.json]
Arms (seeds 0, 1; per-question values averaged over seeds): Rnat, R0 (Part B) and Rfix, Rdrop (Part D). Rfix and Rdrop
train on exactly Rnat's questions, with no wrong stated answer: Rfix corrects it to the gold option, Rdrop removes it."""
import argparse, json, os
import numpy as np
from battery_analysis import cl_boot, cl_perm
from p13a_analysis import load
from p15b_analysis import preds, HERE


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--problems"); ap.add_argument("--out", default=os.path.join(HERE, "results", "p15d_results.json"))
    a = ap.parse_args()
    P = json.load(open(a.problems)); gold = lambda q: P[q]["answer"]
    meta = load("results_ri_base/out/ri_base_meta.json"); F, K = meta["F"], meta["target"]["ORIG"]
    arms = {"keep": preds("p12mm_keep_s{}"), **{k: preds(f"p15_{k}_s{{}}") for k in ("R0", "Rnat", "Rfix", "Rdrop")}}
    te = list(arms["keep"][0])
    NAT = [q for q in F if K[q] != gold(q)]; FC = [q for q in F if K[q] == gold(q)]
    SETS = {"NAT": NAT, "NAT_IMG": [q for q in NAT if P[q].get("image")], "FC": FC, "ALL": te}
    blank = {k: preds(f"p15_{k}_s{{}}", "test_IMG_blank") for k in ("Rfix", "Rdrop")}
    iap = [{q: int(np.argmax(v)) for q, v in json.load(open(f"{HERE}/results_p10_base_s{s}/out/iap20_base_s{s}_test.json")).items()} for s in (0, 1, 2)]
    acc = lambda S, q: np.mean([s[q] == gold(q) for s in S]); fol = lambda S, q: np.mean([s[q] == K[q] for s in S])
    R = {"sets_n": {k: len(v) for k, v in SETS.items()}, "acc": {}, "follow_NAT": {}, "contrasts": {}, "fallback_NAT": {}}
    for k, S in arms.items():
        R["acc"][k] = {n: 100 * float(np.mean([acc(S, q) for q in qs])) for n, qs in SETS.items()}
        R["follow_NAT"][k] = 100 * float(np.mean([fol(S, q) for q in NAT]))
    for k, S in blank.items():
        R["acc"][k + "_IMG_blank"] = {"NAT": 100 * float(np.mean([acc(S, q) for q in NAT]))}

    def contrast(x, y, qs):
        d = np.array([acc(arms[x], q) - acc(arms[y], q) for q in qs]); sk = [P[q]["skill"] for q in qs]
        return {"delta": 100 * float(d.mean()), "ci": cl_boot(d, sk), "p": cl_perm(d, sk)}
    for name, (x, y) in {"exposure_Rnat_minus_Rfix": ("Rnat", "Rfix"), "questions_Rfix_minus_R0": ("Rfix", "R0"),
                         "Rnat_minus_Rdrop": ("Rnat", "Rdrop"), "Rdrop_minus_R0": ("Rdrop", "R0"),
                         "Rdrop_minus_Rfix": ("Rdrop", "Rfix")}.items():
        R["contrasts"][name] = {n: contrast(x, y, SETS[n]) for n in ("NAT", "FC", "ALL")}
    pi = {q: np.mean([d[q] == gold(q) for d in iap]) for q in NAT}
    for k in ("Rfix", "Rdrop"):
        S = arms[k]; res = np.array([acc(S, q) - np.mean([s[q] != K[q] for s in S]) * pi[q] for q in NAT])
        R["fallback_NAT"][k] = {"residual": 100 * float(res.mean()), "ci": cl_boot(res, [P[q]["skill"] for q in NAT])}
    E = R["contrasts"]["exposure_Rnat_minus_Rfix"]["NAT"]; Q = R["contrasts"]["questions_Rfix_minus_R0"]["NAT"]
    big = lambda c: c["ci"][0] > 0 and c["delta"] >= 10
    R["H15d"] = ("both contribute" if big(E) and big(Q) else "exposure drives recovery" if big(E)
                 else "questions drive recovery" if big(Q) else
                 "small effects only" if E["ci"][0] > 0 or Q["ci"][0] > 0 else "neither (inconclusive)")
    json.dump(R, open(a.out, "w"), indent=1, default=float)
    print(json.dumps({k: R[k] for k in ("acc", "follow_NAT", "fallback_NAT", "H15d")}, indent=1, default=float))
    print(json.dumps(R["contrasts"], indent=1, default=float))


if __name__ == "__main__":
    main()
