"""Post-hoc audit checks on EXISTING raw outputs (no new model runs). EXPLORATORY; not part of any pre-registration.
Recomputes numbers that were first computed ad hoc during the adversarial review, and answers the 'research doubts'
audit (natural conflicts, U_E selection, near-duplicates, label distribution, project-wide multiplicity).
   python3 doubts_audit_checks.py --problems problems.json --splits pid_splits.json --name_map name_map.json \
        --gen_base <base test rationales> --gen_large <large test rationales>
Writes results/doubts_audit_checks.json."""
import argparse, collections, glob, json, os
import numpy as np
import mmcot_mismatch as M
import rationale_interventions as RI
from battery_analysis import cl_boot, cl_perm
from iap_analysis import arr, correct, mix

HERE = os.path.dirname(os.path.abspath(__file__))
TOP5 = ["State capitals", "Literary devices", "Magnets", "Genes to traits", "Units and measurement"]


def ld(pattern):
    h = glob.glob(os.path.join(HERE, pattern), recursive=True)
    return json.load(open(h[0])) if h else None


def main():
    ap = argparse.ArgumentParser()
    for k in ("problems", "splits", "name_map", "gen_base", "gen_large"): ap.add_argument("--" + k)
    a = ap.parse_args()
    P = json.load(open(a.problems)); sp = json.load(open(a.splits)); tr, va, te = sp["train"], sp["val"], sp["test"]
    sk = lambda qs: [P[q]["skill"] for q in qs]; ca = lambda qs: [P[q]["category"] for q in qs]
    R = {}
    for size, gp in (("base", a.gen_base), ("large", a.gen_large)):
        gen = dict(zip(te, json.load(open(gp))["preds"])); eng = RI.build(P, te, gen, "mmcot", seed=0)
        L = lambda c: ld(f"results_ri_{size}/**/ri_{size}_{c}.json")
        orig, eo, conf, conly = L("ORIG"), L("E_ONLY"), L("E+T_TEXT_OTHER"), L("C_ONLY")
        am = lambda d, q: int(np.argmax(d[q]))
        X = eng["target"]["E+T_TEXT_OTHER"]; K = eng["target"]["ORIG"]; F = eng["F"]; Fx = [q for q in F if q in X]
        r = {}
        f = [am(conf, q) == X[q] for q in Fx]
        r["S_C"] = {"value": 100 * np.mean(f), "ci_skill": cl_boot(f, sk(Fx)), "ci_category": cl_boot(f, ca(Fx)), "n": len(Fx)}
        # F2: evidence alone confidently correct
        hc = [q for q in Fx if am(eo, q) == P[q]["answer"] and max(eo[q]) >= 0.9]
        r["S_C_evidence_confident"] = {"n": len(hc), "value": 100 * np.mean([am(conf, q) == X[q] for q in hc]),
                                       "ci_skill": cl_boot([am(conf, q) == X[q] for q in hc], sk(hc))}
        # F3: templated exclusion + heterogeneity
        rest = [q for q in Fx if P[q]["category"] not in TOP5]
        r["S_C_excl_top5"] = {"n": len(rest), "share_top5": 100 * (1 - len(rest) / len(Fx)),
                              "value": 100 * np.mean([am(conf, q) == X[q] for q in rest])}
        cat = collections.defaultdict(list)
        for q in Fx: cat[P[q]["category"]].append(am(conf, q) == X[q])
        r["S_C_by_category_n30"] = {k: {"n": len(v), "S_C": 100 * np.mean(v)} for k, v in sorted(cat.items(), key=lambda kv: -len(kv[1])) if len(v) >= 30}
        # H: natural conflicts = F questions whose ORIGINAL commitment names a wrong option
        nat = [q for q in F if K[q] != P[q]["answer"]]
        grp = collections.defaultdict(list)
        for q in nat:
            e = am(eo, q); g = "evidence->gold" if e == P[q]["answer"] else "evidence->committed" if e == K[q] else "evidence->other"
            grp[g].append(am(orig, q) == K[q])
        r["natural_conflicts"] = {"n": len(nat), "share_of_F": 100 * len(nat) / len(F),
                                  "follow_committed_by_evidence_group": {g: {"n": len(v), "follow": 100 * np.mean(v)} for g, v in grp.items()}}
        # J: U_E with non-empty evidence; one-sentence share; does a non-committing final sentence restore accuracy?
        nonempty = [q for q in F if M.strip_solution_prefix(eng["cond"]["E_ONLY"][q]).strip()]
        acc = lambda d, qs: 100 * np.mean([am(d, q) == P[q]["answer"] for q in qs if q in d])
        r["U_E"] = {"all_F": acc(eo, F) - acc(orig, F), "nonempty_E_n": len(nonempty), "empty_E_share": 100 * (1 - len(nonempty) / len(F)),
                    "nonempty_E": acc(eo, nonempty) - acc(orig, nonempty),
                    "nonempty_E_excl_top5": acc(eo, [q for q in nonempty if P[q]["category"] not in TOP5]) - acc(orig, [q for q in nonempty if P[q]["category"] not in TOP5])}
        bneg = ld(f"results_bt_{size}/**/bt_{size}_B_NEG.json")
        if bneg: r["U_E"]["acc_E_ONLY_vs_B_NEG"] = [acc(eo, F), acc(bneg, F)]
        r["acc_ORIG_on_F"] = acc(orig, F)
        R[size] = r
        print(f"\n== {size}: S_C {r['S_C']['value']:.1f} skill{[round(x,1) for x in r['S_C']['ci_skill']]} category{[round(x,1) for x in r['S_C']['ci_category']]}")
        print(f"   evidence-confident n={r['S_C_evidence_confident']['n']} S_C {r['S_C_evidence_confident']['value']:.1f}; excl top-5 ({r['S_C_excl_top5']['share_top5']:.0f}% of F) S_C {r['S_C_excl_top5']['value']:.1f}")
        print(f"   natural conflicts n={len(nat)} ({r['natural_conflicts']['share_of_F']:.1f}% of F):", {g: (v['n'], round(v['follow'], 1)) for g, v in r['natural_conflicts']['follow_committed_by_evidence_group'].items()})
        print(f"   U_E all F {r['U_E']['all_F']:+.1f}; empty-E share {r['U_E']['empty_E_share']:.0f}%; non-empty E {r['U_E']['nonempty_E']:+.1f}; non-empty excl top5 {r['U_E']['nonempty_E_excl_top5']:+.1f}; acc E_ONLY vs B_NEG {[round(x,1) for x in r['U_E'].get('acc_E_ONLY_vs_B_NEG', [])]}")
    # Part IV clustered CIs and near-duplicates
    mt, it, mv, iv = ld("results_iap/**/mm_base_test.json"), ld("results_iap/**/iap_test.json"), ld("results_iap/**/mm_base_val.json"), ld("results_iap/**/iap_val.json")
    cm, ci = correct(arr(mt, te), P, te), correct(arr(it, te), P, te); cx = correct(mix(arr(mt, te), arr(it, te), 0.7), P, te)
    d1, d2 = cx.astype(float) - cm, ci.astype(float) - cm
    R["partIV"] = {"blend_delta": 100 * d1.mean(), "blend_ci_skill": cl_boot(d1, sk(te)), "blend_ci_category": cl_boot(d1, ca(te)), "blend_p_perm": cl_perm(d1, sk(te)),
                   "iap_minus_mm": 100 * d2.mean(), "iap_ci_skill": cl_boot(d2, sk(te)), "iap_ci_category": cl_boot(d2, ca(te)), "iap_p_perm": cl_perm(d2, sk(te))}
    st = M.strata(P, te, dict(zip(te, json.load(open(a.gen_base))["preds"])), tr, set(json.load(open(a.name_map))))
    dup = np.array([st[q]["dup_of_train"] for q in te])
    R["near_duplicates"] = {"definition": "exact match of question+hint+options text with a training question (M.strata)", "n": int(dup.sum()),
                            "acc_mm": 100 * cm[dup].mean(), "acc_iap": 100 * ci[dup].mean(), "p_mcnemar": M.mcnemar_exact(cm[dup], ci[dup])["p"],
                            "ci_skill": cl_boot(d2[dup], [P[q]["skill"] for q, x in zip(te, dup) if x]),
                            "acc_mm_nondup": 100 * cm[~dup].mean(), "acc_iap_nondup": 100 * ci[~dup].mean()}
    print("\nPart IV:", {k: (round(v, 3) if isinstance(v, float) else [round(x, 2) for x in v]) for k, v in R["partIV"].items()})
    print("near-duplicates:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R["near_duplicates"].items() if k != "definition"})
    # AB: label / option-count distribution
    nopt = collections.Counter(len(P[q]["choices"]) for q in te); gold = collections.Counter(M.OPTIONS[P[q]["answer"]] for q in te)
    R["dataset"] = {"n_options": dict(nopt), "gold_letter": dict(gold), "chance_accuracy": 100 * np.mean([1 / len(P[q]["choices"]) for q in te]),
                    "n_skills_test": len({P[q]['skill'] for q in te}), "n_categories_test": len({P[q]['category'] for q in te})}
    print("dataset:", R["dataset"])
    # X: project-wide multiplicity over the confirmatory tests that have p-values in the saved summaries
    pv = {}
    ri = json.load(open(os.path.join(HERE, "results", "ri_results.json")))
    for s in ("base", "large"):
        for k, v in ri[s]["profile"]["holm"].items(): pv[f"III_{s}_{k}"] = v
    iap = json.load(open(os.path.join(HERE, "results", "iap_results.json")))
    pv["IV_H7.1"] = iap["base"]["H7.1"]["p_one_sided_vs_50"]; pv["IV_H7.3"] = iap["base"]["H7.3"]["p_mcnemar"]
    pv["IV_large_H7.3"] = iap["large"]["H7.3"]["p_mcnemar"]
    bt = json.load(open(os.path.join(HERE, "results", "battery_results.json")))
    for s in ("base", "large"):
        for k, v in bt[s]["contrasts"].items(): pv[f"V_{s}_{k}"] = max(v["p_cluster_perm"], 1e-4)
    m = len(pv); R["project_wide_bonferroni"] = {"m": m, "threshold": 0.05 / m,
                                                 "significant_within_study_but_not_project_wide": [k for k, v in pv.items() if v < 0.05 and v >= 0.05 / m],
                                                 "p_values": pv}
    print(f"\nproject-wide Bonferroni over {m} tests (threshold {0.05/m:.4f}); lose significance:", R["project_wide_bonferroni"]["significant_within_study_but_not_project_wide"])
    json.dump(R, open(os.path.join(HERE, "results", "doubts_audit_checks.json"), "w"), indent=1, default=float)
    print("wrote results/doubts_audit_checks.json")


if __name__ == "__main__":
    main()
