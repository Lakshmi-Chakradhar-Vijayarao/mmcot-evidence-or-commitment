"""PLAN_v15 Part D inputs (built offline, before any run). Question set = the Rnat arm, unchanged. On the W questions in
it (out-of-fold rationale states exactly one option, and it is wrong), the stated answer is edited with the frozen
PLAN_v12 helpers:
  Rfix : the named option is swapped for the gold option (phase12._swap_option); when the gold option is itself a
         sentence (ends in '.' or contains ';'), the commitment becomes 'So, <gold option>.' (audit 1, before freezing); if the swap fails or the edited text does not
         parse to the gold option, the commitment is removed instead (as Rdrop).
  Rdrop: the commitment sentence is removed (phase12 'remove' logic), leaving the evidence. Removal repeats
         (at most 5 rounds) while a remaining sentence still commits to a wrong option.
Every other rationale is byte-identical to the Part B input. Writes results_p13s1/p15d_{Rfix,Rdrop}_rationales.json and
results_p13s1/p15d_arms.json (arms Rfix, Rdrop = Rnat's question list)."""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
import rationale_interventions as RI, phase12 as P12

def main(problems):
    P = json.load(open(problems)); A = json.load(open(f"{HERE}/results_p13s1/p15_arms.json"))
    oof = {}
    for k in (0, 1): oof.update(json.load(open(f"{HERE}/results_p13s1/p13s1_f{k}_rationales.json")))
    W = []
    for q, r in oof.items():
        parts = RI.split_mmcot(P, q, r if r.startswith("Solution") else "Solution: " + r)
        if parts is not None and parts[2] != P[q]["answer"]: W.append(q)
    assert sorted(W) == sorted(A["W"]), (len(W), len(A["W"]))
    qs = A["arms"]["Rnat"]; Wn = sorted(set(W) & set(qs))
    out = {"Rfix": dict(oof), "Rdrop": dict(oof)}; stat = {"Rfix": {}, "Rdrop": {}}
    sp = lambda q, r: RI.split_mmcot(P, q, r if r.startswith("Solution") else "Solution: " + r)
    def remove(q, r):
        _, C, _ = sp(q, r); i = r.rfind(C); assert i >= 0, q
        return re.sub(r"\s{2,}", " ", (r[:i] + r[i + len(C):]).strip())
    def clean(q, r):  # repeat removal while the (new) commitment still names a wrong option; at most 5 rounds
        for _ in range(5):
            p = sp(q, r)
            if p is None or p[2] == P[q]["answer"]: return r
            r = remove(q, r)
        raise RuntimeError(q)
    for q in Wn:
        r = oof[q]; E, C, k = sp(q, r); i = r.rfind(C); assert i >= 0, q
        out["Rdrop"][q] = clean(q, remove(q, r)); stat["Rdrop"]["removed"] = stat["Rdrop"].get("removed", 0) + 1
        g = P[q]["choices"][P[q]["answer"]].strip()
        if g.endswith(".") or ";" in g:  # sentence-like gold option: swapping the phrase garbles the sentence (audit 1)
            new = "So, " + g[0].lower() + g[1:] + ("" if g.endswith(".") else ".")
        else:
            new = P12._swap_option(P, q, C, k, P[q]["answer"])
        if new is None: out["Rfix"][q] = clean(q, remove(q, r)); s = "swap_failed_removed"
        else:
            fx = r[:i] + new + r[i + len(C):]; p = sp(q, fx)
            if p is not None and p[2] == P[q]["answer"]: out["Rfix"][q] = fx; s = "fixed"
            else: out["Rfix"][q] = clean(q, remove(q, r)); s = "fix_unparsed_removed"
        stat["Rfix"][s] = stat["Rfix"].get(s, 0) + 1
    # check: no rationale in either arm's question set states a wrong option
    for a in out:
        bad = 0; stated = 0
        for q in qs:
            r = out[a][q]; p = RI.split_mmcot(P, q, r if r.startswith("Solution") else "Solution: " + r)
            if p is not None: stated += 1; bad += p[2] != P[q]["answer"]
        stat[a].update(stated=stated, stated_wrong=bad, stated_wrong_share=100 * bad / stated)
    stat["Rnat_W"] = len(Wn)
    for a in out: json.dump(out[a], open(f"{HERE}/results_p13s1/p15d_{a}_rationales.json", "w"))
    json.dump({"seed": A["seed"], "N": A["N"], "W": A["W"], "W_in_Rnat": len(Wn), "arms": {"Rfix": qs, "Rdrop": qs}},
              open(f"{HERE}/results_p13s1/p15d_arms.json", "w"))
    print(json.dumps(stat, indent=1))

if __name__ == "__main__":
    main(sys.argv[1])
