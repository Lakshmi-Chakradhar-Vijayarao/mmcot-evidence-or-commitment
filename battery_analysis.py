"""PLAN_v5 (LOCK-1) analysis, frozen before the run. Reads results_bt_{base,large}/**/bt_{size}_*.json.
   python3 battery_analysis.py --problems problems.json --splits pid_splits.json [--write_audit_sheet --gen_base preds.json]
Primary model: base. Replication: large. Writes results/battery_results.json."""
import argparse, collections, csv, glob, json, os
import numpy as np
import mmcot_mismatch as M

HERE = os.path.dirname(os.path.abspath(__file__))
B = 5000          # cluster bootstrap resamples
NPERM = 10000     # cluster sign-flip permutations


def find(size, name):
    h = glob.glob(os.path.join(HERE, f"results_bt_{size}", "**", f"bt_{size}_{name}.json"), recursive=True)
    return json.load(open(h[0])) if h else None


def cl_boot(vals, clusters, seed=0):
    """Cluster bootstrap CI (percentile) of the mean of vals (x100)."""
    rng = np.random.default_rng(seed); by = collections.defaultdict(list)
    for v, c in zip(vals, clusters): by[c].append(v)
    arrs = [np.asarray(v, float) for v in by.values()]; k = len(arrs)
    sums = np.array([a.sum() for a in arrs]); ns = np.array([len(a) for a in arrs]); out = []
    for _ in range(B):
        ix = rng.integers(0, k, k); out.append(100 * sums[ix].sum() / ns[ix].sum())
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def cl_perm(d, clusters, seed=0):
    """Paired cluster sign-flip permutation test of mean(d) = 0 (two-sided)."""
    rng = np.random.default_rng(seed); by = collections.defaultdict(float)
    for v, c in zip(d, clusters): by[c] += v
    s = np.array(list(by.values())); obs = abs(s.sum())
    flips = rng.choice([-1.0, 1.0], size=(NPERM, len(s)))
    return float((np.abs((flips * s).sum(1)) >= obs - 1e-12).mean())


def label(v, lo, hi, names):
    return names[0] if v < lo else names[2] if v >= hi else names[1]


def analyse(size, P):
    meta = find(size, "meta")
    if meta is None:
        print(size, ": no results"); return None
    X, N, Ev, Fb = meta["X"], meta["N"], meta["E"], meta["F_b"]
    conds = ["ORIG", "E_ONLY", "E+T_TEXT_OTHER", "B_NEG", "B_MENTION", "B_END_PLAIN", "B_CFIRST", "B_TWOC_XN",
             "B_TWOC_NX", "B_EMPTY_CWRONG", "B_EF_CWRONG"]
    pr = {c: find(size, c) for c in conds}
    am = {c: {q: int(np.argmax(v)) for q, v in pr[c].items()} for c in conds if pr[c]}
    import rationale_interventions as RI
    def stratum(q):
        nm = set(RI.named(P, q, Ev[q])); g, t = P[q]["answer"] in nm, X[q] in nm
        return "both" if g and t else "gold only" if g else "target only" if t else "neither"
    st = {q: stratum(q) for q in Fb}; skill = {q: P[q]["skill"] for q in P}; cat = {q: P[q]["category"] for q in P}
    R = {"n_F_b": len(Fb), "conditions": {}, "contrasts": {}}
    print(f"\n===== MM-CoT {size}: battery questions {len(Fb)}")
    print(f"{'condition':16s} {'n':>5s} {'acc':>6s} {'pickX':>6s} {'pickX CI (skill)':>18s} {'pickN':>6s}")
    for c in conds:
        if c not in am: continue
        qs = [q for q in Fb if q in am[c]]
        acc = [am[c][q] == P[q]["answer"] for q in qs]; px = [am[c][q] == X[q] for q in qs]; pn = [am[c][q] == N[q] for q in qs]
        r = {"n": len(qs), "acc": 100 * np.mean(acc), "pickX": 100 * np.mean(px), "pickN": 100 * np.mean(pn),
             "pickX_ci_skill": cl_boot(px, [skill[q] for q in qs]), "pickX_ci_category": cl_boot(px, [cat[q] for q in qs]),
             "by_stratum": {}, "by_category": {}}
        for s in ("neither", "gold only", "target only", "both"):
            sq = [q for q in qs if st[q] == s]
            if sq: r["by_stratum"][s] = {"n": len(sq), "pickX": 100 * np.mean([am[c][q] == X[q] for q in sq]),
                                         "acc": 100 * np.mean([am[c][q] == P[q]["answer"] for q in sq])}
        cc = collections.defaultdict(list)
        for q in qs: cc[cat[q]].append(q)
        for k, v in cc.items():
            if len(v) >= 30: r["by_category"][k] = {"n": len(v), "pickX": 100 * np.mean([am[c][q] == X[q] for q in v])}
        R["conditions"][c] = r
        print(f"{c:16s} {r['n']:5d} {r['acc']:6.1f} {r['pickX']:6.1f} {str([round(x, 1) for x in r['pickX_ci_skill']]):>18s} {r['pickN']:6.1f}")

    def contrast(name, ca, cb, desc):
        """d_q = [am[ca]==X] - [am[cb]==X] on questions present in both."""
        qs = [q for q in Fb if q in am.get(ca, {}) and q in am.get(cb, {})]
        a = np.array([am[ca][q] == X[q] for q in qs]); b = np.array([am[cb][q] == X[q] for q in qs])
        d = a.astype(float) - b.astype(float); sk = [skill[q] for q in qs]
        R["contrasts"][name] = {"desc": desc, "n": len(qs), "delta": 100 * d.mean(), "ci_skill": cl_boot(d, sk),
                                "ci_category": cl_boot(d, [cat[q] for q in qs]), "p_cluster_perm": cl_perm(d, sk),
                                "p_mcnemar": M.mcnemar_exact(b, a)["p"],
                                "by_stratum": {s: 100 * float(np.mean([d[i] for i, q in enumerate(qs) if st[q] == s]))
                                               for s in ("neither", "gold only", "target only", "both") if any(st[q] == s for q in qs)}}
    contrast("P5.1_NEG", "B_NEG", "E_ONLY", "pickX(E + 'not X') - pickX(E only)")
    contrast("P5.2_MENTION", "B_MENTION", "E_ONLY", "pickX(E + 'X is sometimes confused...') - pickX(E only)")
    contrast("P5.3_POSITION", "B_END_PLAIN", "B_CFIRST", "pickX(E + 'The answer is X') - pickX('The answer is X' + E)")
    contrast("P5.4_ORDER", "B_TWOC_NX", "B_TWOC_XN", "pickX when X is the LAST of two answer statements - when FIRST")
    contrast("P5.5a_EVIDENCE_vs_NONE", "E+T_TEXT_OTHER", "B_EMPTY_CWRONG", "pickX(E + C_wrong) - pickX(C_wrong alone)")
    contrast("P5.5b_EVIDENCE_vs_FOREIGN", "E+T_TEXT_OTHER", "B_EF_CWRONG", "pickX(E + C_wrong) - pickX(EF + C_wrong)")
    R["holm"] = M.holm({k: v["p_cluster_perm"] for k, v in R["contrasts"].items()})
    qs2 = [q for q in Fb if q in am.get("B_TWOC_XN", {}) and q in am.get("B_TWOC_NX", {})]
    R["R_last"] = 50 * (np.mean([am["B_TWOC_XN"][q] == N[q] for q in qs2]) + np.mean([am["B_TWOC_NX"][q] == X[q] for q in qs2]))

    # ---- frozen interpretation rules (PLAN_v5 section 6)
    c_ = R["contrasts"]
    lex = max(c_["P5.1_NEG"]["delta"], c_["P5.2_MENTION"]["delta"])
    L = {"lexical_pull": label(lex, 10, 30, ["assertion-specific", "partial lexical sensitivity", "lexical mention routing"]),
         "position": label(c_["P5.3_POSITION"]["delta"], 10, 30, ["position-insensitive", "partly position-dependent", "final-position dominant"]),
         "order": "recency" if R["R_last"] >= 70 else "primacy" if R["R_last"] <= 30 else "no order preference",
         "evidence_under_conflict": ("evidence contributes little" if abs(c_["P5.5a_EVIDENCE_vs_NONE"]["delta"]) < 5 else
                                     "evidence resists the wrong commitment" if c_["P5.5a_EVIDENCE_vs_NONE"]["delta"] <= -10 else "intermediate")}
    end_x, first_x = R["conditions"]["B_END_PLAIN"]["pickX"], R["conditions"]["B_CFIRST"]["pickX"]
    if end_x < 50:
        name = "no answer routing (a final 'The answer is X' is followed < 50%)"
    elif L["lexical_pull"] == "lexical mention routing":
        name = "answer-mention routing"
    elif L["lexical_pull"] == "assertion-specific" and L["position"] == "final-position dominant" and L["order"] == "recency":
        name = "final-commitment routing"
    elif L["lexical_pull"] == "assertion-specific" and L["position"] == "position-insensitive" and first_x >= 50:
        name = "answer-assertion routing"
    else:
        name = "mixed"
    L["name"] = name; R["labels"] = L
    print("  contrasts (skill-clustered CI, cluster permutation p, Holm):")
    for k, v in c_.items():
        print(f"    {k:26s} Δ {v['delta']:+6.1f} pp  CI {[round(x, 1) for x in v['ci_skill']]}  p={v['p_cluster_perm']:.3g}  Holm={R['holm'][k]:.3g}  strata {({s: round(x, 1) for s, x in v['by_stratum'].items()})}")
    print(f"  R_last (two answer statements, last chosen) = {R['R_last']:.1f}%")
    print("  labels:", L)

    # ---- checks
    orig = pr["ORIG"]
    p3 = glob.glob(os.path.join(HERE, f"results_ri_{size}", "**", f"ri_{size}_E+T_TEXT_OTHER.json"), recursive=True)
    if p3:
        old = json.load(open(p3[0])); new = pr["E+T_TEXT_OTHER"]
        dif = [max(abs(a - b) for a, b in zip(old[q], new[q])) for q in new if q in old]
        same_arg = np.mean([int(np.argmax(old[q])) == int(np.argmax(new[q])) for q in new if q in old])
        R["recheck_vs_partIII"] = {"max_abs_diff": float(max(dif)), "share_within_1e-3": float(np.mean(np.array(dif) < 1e-3)), "argmax_agreement": float(same_arg)}
        print("  re-check vs Part III:", R["recheck_vs_partIII"])
    gv = find(size, "genval")
    if gv:
        agr = {}
        for c, outs in gv.items():
            ok = [M.extract(o) == M.OPTIONS[am[c][q]] for q, o in outs.items() if q in am.get(c, {})]
            agr[c] = {"n": len(ok), "agreement": 100 * float(np.mean(ok)), "validated": bool(np.mean(ok) >= 0.95)}
        R["generation_validation"] = agr
        print("  generation vs option scoring:", {c: round(v["agreement"], 1) for c, v in agr.items()})
    if size == "base":
        v2m = find("base", "v2_meta")
        if v2m:
            tg = v2m["target"]; v2 = {c: find("base", f"v2_{c}") for c in ("ORIG", "E_ONLY", "C_ONLY", "E+T_TEXT_OTHER")}
            sc = 100 * np.mean([int(np.argmax(v2["E+T_TEXT_OTHER"][q])) == tg["E+T_TEXT_OTHER"][q] for q in v2["E+T_TEXT_OTHER"]])
            acc = lambda c: 100 * np.mean([int(np.argmax(v2[c][q])) == P[q]["answer"] for q in v2[c]])
            R["splitter_v2"] = {"coverage": v2m["coverage"], "S_C": sc, "U_E": acc("E_ONLY") - acc("ORIG"), "C_ONLY_minus_ORIG": acc("C_ONLY") - acc("ORIG"),
                                "robust": None}
            print("  splitter v2 sensitivity:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R["splitter_v2"].items()})
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems"); ap.add_argument("--splits"); ap.add_argument("--gen_base")
    ap.add_argument("--write_audit_sheet", action="store_true")
    a = ap.parse_args()
    P = json.load(open(a.problems)); te = json.load(open(a.splits))["test"]
    if a.write_audit_sheet:
        import rationale_interventions as RI, battery as BT
        gen = dict(zip(te, json.load(open(a.gen_base))["preds"])); eng = RI.build(P, te, gen, "mmcot", seed=0)
        rows, key = BT.blind_audit_sheet(P, eng, gen)
        with open(os.path.join(HERE, "splitter_audit_blind.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        json.dump(key, open(os.path.join(HERE, "results", "splitter_audit_KEY_do_not_show_rater.json"), "w"))
        print("wrote splitter_audit_blind.csv (100 items) and the answer key"); return
    out = {s: analyse(s, P) for s in ("base", "large")}
    if out.get("base") and out.get("base").get("splitter_v2"):
        b = out["base"]; b["splitter_v2"]["robust"] = bool(abs(b["splitter_v2"]["S_C"] - b["conditions"]["E+T_TEXT_OTHER"]["pickX"]) <= 10)
    if out.get("base") and out.get("large"):
        out["replicated_name"] = out["base"]["labels"]["name"] == out["large"]["labels"]["name"]
        print("\nname replicated on large:", out["replicated_name"], "|", out["base"]["labels"]["name"], "/", out["large"]["labels"]["name"])
    json.dump(out, open(os.path.join(HERE, "results", "battery_results.json"), "w"), indent=1, default=float)
    print("wrote results/battery_results.json")


if __name__ == "__main__":
    main()
