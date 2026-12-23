"""PLAN_v4 (Phase 7) analysis: independent answer path (IAP) vs MM-CoT; H7.1–H7.4 as pre-registered.
   python3 iap_analysis.py --problems problems.json --splits pid_splits.json --name_map name_map.json --gen_base <base rationale test preds>
Reads results_iap/**/{mm_base,mm_large,iap}_{val,test}.json and results_ri_base/**/ri_base_meta.json (the factorial set F).
Writes results/iap_results.json."""
import argparse, glob, json, os
import numpy as np
from scipy.stats import binomtest
import mmcot_mismatch as M

HERE = os.path.dirname(os.path.abspath(__file__))
GRID = [round(0.1 * i, 1) for i in range(11)]


def find(name, sub="results_iap"):
    hits = glob.glob(os.path.join(HERE, sub, "**", name + ".json"), recursive=True)
    return json.load(open(hits[0])) if hits else None


def arr(pr, qids):
    return [np.asarray(pr[q], float) for q in qids]


def correct(ps, P, qids):
    return np.array([int(np.argmax(p)) == P[q]["answer"] for p, q in zip(ps, qids)])


def mix(pa, pb, w):
    out = []
    for a, b in zip(pa, pb):
        l = (1 - w) * np.log(a + 1e-12) + w * np.log(b + 1e-12); e = np.exp(l - l.max()); out.append(e / e.sum())
    return out


def aurc(c, conf):
    o = np.argsort(-conf, kind="mergesort"); cc = c[o].astype(float)
    return float((1 - np.cumsum(cc) / np.arange(1, len(cc) + 1)).mean())


def acc_at(c, conf, cov):
    o = np.argsort(-conf, kind="mergesort"); k = int(round(cov * len(c)))
    return 100 * float(c[o][:k].mean())


def boot_ci(fn, n, B=10000, seed=0):
    rng = np.random.default_rng(seed); v = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def analyse(tag, P, va, te, mm_v, mm_t, ia_v, ia_t, only_wrong, F, dup=frozenset()):
    pmv, pmt, piv, pit = arr(mm_v, va), arr(mm_t, te), arr(ia_v, va), arr(ia_t, te)
    cm, ci = correct(pmt, P, te), correct(pit, P, te)
    R = {"acc_mm_test": 100 * cm.mean(), "acc_iap_test": 100 * ci.mean(),
         "acc_mm_val": 100 * correct(pmv, P, va).mean(), "acc_iap_val": 100 * correct(piv, P, va).mean()}
    # H7.1 independence on the wrong-only stratum
    S = np.array([q in only_wrong for q in te])
    k, n = int(ci[S].sum()), int(S.sum())
    R["H7.1"] = {"n": n, "acc_iap": 100 * k / n, "acc_mm": 100 * cm[S].mean(),
                 "p_one_sided_vs_50": binomtest(k, n, 0.5, alternative="greater").pvalue}
    # H7.2 complementarity
    orc = cm | ci
    R["H7.2"] = {"oracle": 100 * orc.mean(), "gain_over_mm": 100 * (orc.mean() - cm.mean()),
                 "gain_ci": boot_ci(lambda i: 100 * (orc[i].mean() - cm[i].mean()), len(te))}
    R["H7.2"]["pass"] = bool(R["H7.2"]["gain_over_mm"] >= 5)
    # H7.3 val-tuned log-linear mix
    val_acc = {w: 100 * correct(mix(pmv, piv, w), P, va).mean() for w in GRID}
    best = max(val_acc.values()); w = min(x for x in GRID if val_acc[x] == best)
    pxt = mix(pmt, pit, w); cx = correct(pxt, P, te)
    d, lo, hi = M.paired_bootstrap(cm, cx)
    R["H7.3"] = {"val_acc_by_w": val_acc, "w": w, "acc_mix_test": 100 * cx.mean(), "delta_vs_mm": d, "ci": [lo, hi],
                 "p_mcnemar": M.mcnemar_exact(cm, cx)["p"], "mm_right_mix_wrong": int((cm & ~cx).sum()),
                 "mm_wrong_mix_right": int((~cm & cx).sum())}
    R["H7.3"]["wrong_only"] = {"n": int(S.sum()), "acc_mm": 100 * cm[S].mean(), "acc_mix": 100 * cx[S].mean(),
                               "fixed": int((~cm & cx)[S].sum()), "broken": int((cm & ~cx)[S].sum())}
    # H7.4 selective prediction
    conf_mix = np.array([p.max() for p in pxt]); conf_mm = np.array([p.max() for p in pmt])
    agree = np.array([int(np.argmax(a)) == int(np.argmax(b)) for a, b in zip(pmt, pit)])
    R["H7.4"] = {"acc_at_80_mix": acc_at(cx, conf_mix, 0.8), "acc_at_80_mm_conf": acc_at(cm, conf_mm, 0.8),
                 "aurc_mix": aurc(cx, conf_mix), "aurc_mm_conf": aurc(cm, conf_mm),
                 "acc_at": {str(c): acc_at(cx, conf_mix, c) for c in (0.5, 0.7, 0.8, 0.9, 1.0)},
                 "agree_coverage": 100 * agree.mean(), "agree_acc": 100 * cm[agree].mean(),
                 "disagree_acc_mm": 100 * cm[~agree].mean(), "disagree_acc_iap": 100 * ci[~agree].mean(),
                 "part2_reference": {"acc_at_80": 93.0, "aurc": 0.079}}
    R["H7.4"]["pass"] = bool(R["H7.4"]["acc_at_80_mix"] >= 93.0)
    # like-for-like with Part II: keep MM-CoT's own answers, change only the ranking score (blend prob of MM's option)
    conf_rank = np.array([px[int(np.argmax(pm))] for px, pm in zip(pxt, pmt)])
    R["H7.4"]["ranking_only"] = {"acc_at_80": acc_at(cm, conf_rank, 0.8), "aurc": aurc(cm, conf_rank)}
    # breakdown: factorial set F (explicit commitment) vs rest
    inF = np.array([q in F for q in te])
    R["by_F"] = {name: {"n": int(m.sum()), "acc_mm": 100 * cm[m].mean(), "acc_iap": 100 * ci[m].mean(),
                        "acc_mix": 100 * cx[m].mean(), "oracle": 100 * orc[m].mean(), "agree": 100 * agree[m].mean()}
                 for name, m in (("F", inF), ("not_F", ~inF))}
    # EXPLORATORY (not pre-registered): IAP vs MM-CoT head to head, overall and by stratum
    def h2h(m):
        d_, lo_, hi_ = M.paired_bootstrap(cm[m], ci[m])
        return {"n": int(m.sum()), "acc_mm": 100 * cm[m].mean(), "acc_iap": 100 * ci[m].mean(), "delta_iap_minus_mm": d_,
                "ci": [lo_, hi_], "p_mcnemar": M.mcnemar_exact(cm[m], ci[m])["p"]}
    isdup = np.array([q in dup for q in te]); allm = np.ones(len(te), bool)
    R["exploratory_iap_vs_mm"] = {"all": h2h(allm), "F": h2h(inF), "not_F": h2h(~inF),
                                  "dup_of_train": h2h(isdup), "not_dup": h2h(~isdup)}
    R["holm"] = M.holm({"H7.1": R["H7.1"]["p_one_sided_vs_50"], "H7.3": R["H7.3"]["p_mcnemar"]})
    # PLAN_v4: H7.1 = one-sided binomial vs 50%, H7.3 = McNemar + CI; both Holm-corrected together
    R["H7.1"]["pass"] = bool(R["H7.1"]["acc_iap"] >= 50 and R["holm"]["H7.1"] < 0.05)
    R["H7.3"]["pass"] = bool(R["H7.3"]["delta_vs_mm"] > 0 and R["H7.3"]["ci"][0] > 0 and R["holm"]["H7.3"] < 0.05)
    print(f"\n===== {tag}")
    print(f"  accuracy test: MM {R['acc_mm_test']:.2f} | IAP {R['acc_iap_test']:.2f}   (val: MM {R['acc_mm_val']:.2f} | IAP {R['acc_iap_val']:.2f})")
    h = R["H7.1"]; print(f"  H7.1 wrong-only stratum n={h['n']}: IAP {h['acc_iap']:.1f}% vs MM {h['acc_mm']:.1f}%  p={h['p_one_sided_vs_50']:.2g}  pass={h['pass']}")
    h = R["H7.2"]; print(f"  H7.2 oracle {h['oracle']:.2f} (+{h['gain_over_mm']:.2f} pp, CI {h['gain_ci'][0]:.2f}–{h['gain_ci'][1]:.2f})  pass={h['pass']}")
    h = R["H7.3"]; print(f"  H7.3 w={h['w']}  mix {h['acc_mix_test']:.2f}  Δ {h['delta_vs_mm']:+.2f} pp [{h['ci'][0]:+.2f}, {h['ci'][1]:+.2f}]  McNemar p={h['p_mcnemar']:.3g} ({h['mm_wrong_mix_right']} fixed / {h['mm_right_mix_wrong']} broken)  pass={h['pass']}")
    print("       val acc by w:", {k: round(v, 2) for k, v in h["val_acc_by_w"].items()})
    h = R["H7.4"]; print(f"  H7.4 acc@80% mix {h['acc_at_80_mix']:.2f} (MM conf {h['acc_at_80_mm_conf']:.2f}; Part II 93.0)  AURC mix {h['aurc_mix']:.3f} (MM {h['aurc_mm_conf']:.3f}; Part II 0.079)  pass={h['pass']}")
    print(f"       ranking-only (MM answers, blend confidence): acc@80% {h['ranking_only']['acc_at_80']:.2f}  AURC {h['ranking_only']['aurc']:.3f}")
    w_ = R["H7.3"]["wrong_only"]; print(f"       blend on wrong-only stratum: MM {w_['acc_mm']:.1f}% -> mix {w_['acc_mix']:.1f}% ({w_['fixed']} fixed / {w_['broken']} broken)")
    print(f"       agreement: coverage {h['agree_coverage']:.1f}%, accuracy {h['agree_acc']:.2f}%; on disagreements MM {h['disagree_acc_mm']:.1f}% vs IAP {h['disagree_acc_iap']:.1f}%")
    for k2, v in R["by_F"].items(): print(f"  {k2:6s}", {a: round(b, 2) if isinstance(b, float) else b for a, b in v.items()})
    print("  EXPLORATORY IAP vs MM-CoT (not pre-registered):")
    for k2, v in R["exploratory_iap_vs_mm"].items():
        print(f"    {k2:12s} n={v['n']:4d}  MM {v['acc_mm']:.2f}  IAP {v['acc_iap']:.2f}  Δ {v['delta_iap_minus_mm']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]  p={v['p_mcnemar']:.3g}")
    print("  Holm:", {k2: f"{v:.3g}" for k2, v in R["holm"].items()})
    return R


def ensemble_control(P, te, mm_v, mm_t, ia_v, ia_t):
    """EXPLORATORY: same val-tuned blend with a rationale-reading second model (Part II's cross-fitted C2A/C2B),
    each tuned on the validation half that model was not trained on; the IAP blend is re-tuned on the same half."""
    D = os.path.join(HERE, "results_sprintB")
    cm = correct(arr(mm_t, te), P, te); out = {}
    for fold in ("A", "B"):
        c2v, c2t = find(f"op_C2{fold}_val_heldout", "results_sprintB"), find(f"op_C2{fold}_test_greedy", "results_sprintB")
        if c2v is None or c2t is None:
            continue
        held = sorted(c2v, key=int)
        pmv = arr(mm_v, held)
        row = {"held_val_n": len(held)}
        for name, sv, st_ in (("C2_rationale_reading", c2v, c2t), ("IAP_rationale_free", ia_v, ia_t)):
            psv = arr(sv, held)
            va_acc = {w: correct(mix(pmv, psv, w), P, held).mean() for w in GRID}
            best = max(va_acc.values()); w = min(x for x in GRID if va_acc[x] == best)
            cx = correct(mix(arr(mm_t, te), arr(st_, te), w), P, te)
            d, lo, hi = M.paired_bootstrap(cm, cx)
            dis = np.mean([int(np.argmax(a)) != int(np.argmax(b)) for a, b in zip(arr(mm_t, te), arr(st_, te))])
            row[name] = {"w": w, "acc_mix": 100 * cx.mean(), "delta_vs_mm": d, "ci": [lo, hi],
                         "p_mcnemar": M.mcnemar_exact(cm, cx)["p"], "disagree_with_mm_pct": 100 * dis}
        out[fold] = row
    print("\n  EXPLORATORY ensemble control (is it independence, or just ensembling?):")
    for fold, row in out.items():
        for name in ("C2_rationale_reading", "IAP_rationale_free"):
            r = row[name]
            print(f"    fold {fold} {name:22s} w={r['w']}  mix {r['acc_mix']:.2f}  Δ {r['delta_vs_mm']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p={r['p_mcnemar']:.3g}  disagrees with MM on {r['disagree_with_mm_pct']:.1f}%")
    return out


def aurc_vs_part2(P, te, mm_t, ia_t, w, B=2000, seed=0):
    """EXPLORATORY (added check): AURC of MM-CoT's own answers ranked by (a) the blend's prob of MM's option and
    (b) Part II's sampled-rationale score pm = mean(greedy + 3 sampled option probs) at MM's option; paired bootstrap."""
    pB = find("op_B_test_greedy", "results_sprintB") or find("op_B_test_greedy", "results_sprintA")
    ps = [find(f"op_B_test_s{k}", "results_sprintA") for k in range(3)]
    if pB is None or any(x is None for x in ps):
        print("  Part II sample files missing; skipped"); return None
    pmt = arr(mm_t, te); pxt = mix(pmt, arr(ia_t, te), w)
    aB = [int(np.argmax(np.asarray(pB[q]))) for q in te]
    cB = np.array([a_ == P[q]["answer"] for a_, q in zip(aB, te)])
    pm2 = np.array([(np.asarray(pB[q]) + sum(np.asarray(x[q]) for x in ps))[a_] / 4.0 for a_, q in zip(aB, te)])
    blend = np.array([px[a_] for px, a_ in zip(pxt, aB)])
    rng = np.random.default_rng(seed); n = len(te)
    diffs = []
    for _ in range(B):
        ix = rng.integers(0, n, n); diffs.append(aurc(cB[ix], blend[ix]) - aurc(cB[ix], pm2[ix]))
    out = {"same_answers_as_mm_base": float(np.mean([a_ == int(np.argmax(p_)) for a_, p_ in zip(aB, pmt)])),
           "aurc_blend": aurc(cB, blend), "aurc_part2_pm": aurc(cB, pm2),
           "acc80_blend": acc_at(cB, blend, 0.8), "acc80_part2_pm": acc_at(cB, pm2, 0.8),
           "diff_ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
    print(f"\n  EXPLORATORY abstention vs Part II (same MM-CoT answers; agreement with mm_base answers {out['same_answers_as_mm_base']:.4f}):")
    print(f"    AURC blend {out['aurc_blend']:.4f} vs Part II {out['aurc_part2_pm']:.4f}; diff CI [{out['diff_ci'][0]:+.4f}, {out['diff_ci'][1]:+.4f}]; acc@80 {out['acc80_blend']:.2f} vs {out['acc80_part2_pm']:.2f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("problems", "splits", "name_map", "gen_base"):
        ap.add_argument("--" + k)
    a = ap.parse_args()
    P = json.load(open(a.problems)); sp = json.load(open(a.splits)); tr, va, te = sp["train"], sp["val"], sp["test"]
    gen = dict(zip(te, json.load(open(a.gen_base))["preds"]))
    st = M.strata(P, te, gen, tr, set(json.load(open(a.name_map))))
    only_wrong = {q for q in te if st[q]["gen_mentions_only_wrong"]}
    dup = frozenset(q for q in te if st[q]["dup_of_train"])
    print(f"wrong-only stratum {len(only_wrong)}, near-duplicates of train {len(dup)}")
    F = set(find("ri_base_meta", "results_ri_base")["F"])
    ia_v, ia_t = find("iap_val"), find("iap_test")
    log = find("iap_train_log")
    out = {"train_log": log}
    if log: print("IAP checkpoints:", log["val_hist"], "best", log["best"])
    out["base"] = analyse("IAP + MM-CoT base (primary)", P, va, te, find("mm_base_val"), find("mm_base_test"), ia_v, ia_t, only_wrong, F, dup)
    out["ensemble_control"] = ensemble_control(P, te, find("mm_base_val"), find("mm_base_test"), ia_v, ia_t)
    out["abstention_vs_part2"] = aurc_vs_part2(P, te, find("mm_base_test"), ia_t, out["base"]["H7.3"]["w"])
    if find("mm_large_test") and find("mm_large_val"):
        out["large"] = analyse("IAP + MM-CoT large (secondary; wrong-only stratum is the base one)", P, va, te,
                               find("mm_large_val"), find("mm_large_test"), ia_v, ia_t, only_wrong, F, dup)
    json.dump(out, open(os.path.join(HERE, "results", "iap_results.json"), "w"), indent=1, default=float)
    print("\nwrote results/iap_results.json")


if __name__ == "__main__":
    main()
