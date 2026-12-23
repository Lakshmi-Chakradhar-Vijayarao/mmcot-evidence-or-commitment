"""
PLAN_v2 analysis: Q1 (rationale marginal), Q2 (go/no-go signal AUROC), Q3 (gate vs fixed policies, ceiling recovery),
Q4 (abstention: AURC / ECE), plus the secondary K-curve and corruption analyses.
  python3 sprint_analysis.py --problems problems.json --splits pid_splits.json --a results_sprintA --b results_sprintB
Writes results/sprint_results.json and prints a report.
"""
import argparse, glob, json, os
import numpy as np
import mmcot_mismatch as M

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)


def load(dirs, name):
    for d in dirs:
        h = glob.glob(os.path.join(d, "**", f"{name}.json"), recursive=True)
        if h:
            return json.load(open(h[0]))
    return None


def auroc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    r = np.argsort(np.argsort(s, kind="mergesort"), kind="mergesort") + 1.0
    for v in np.unique(s):                       # average ranks for ties
        m = s == v; r[m] = r[m].mean()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def aurc(correct, conf):
    o = np.argsort(-conf, kind="mergesort"); c = correct[o].astype(float)
    risk = 1 - np.cumsum(c) / np.arange(1, len(c) + 1)
    return float(risk.mean())


def ece(correct, conf, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def boot(fn, n_items, n=5000):
    vals = [fn(rng.integers(0, n_items, n_items)) for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems"); ap.add_argument("--splits")
    ap.add_argument("--a", default=os.path.join(HERE, "results_sprintA")); ap.add_argument("--b", default=os.path.join(HERE, "results_sprintB"))
    ap.add_argument("--gen_test", help="released stage-1 test rationales (predictions_ans_test.json of mm-cot-base-rationale)")
    a = ap.parse_args(); D = [a.a, a.b]
    P = json.load(open(a.problems)); sp = json.load(open(a.splits)); te, va = sp["test"], sp["val"]
    split = load(D, "val_split"); VA, VB = split["A"], split["B"]
    R = {"pilot": {j: load(D, f"pilot_{j}") for j in "AB"}}
    gold = lambda qs: np.array([P[q]["answer"] for q in qs])
    am = lambda op, qs: np.array([int(np.argmax(op[q])) for q in qs])
    vec = lambda op, q: np.asarray(op[q], float)

    # ---------------- per-question signal table (label-free)
    def table(qs, split_name, opT):
        opB = load(D, f"op_B_{split_name}_greedy"); ss = [load(D, f"op_B_{split_name}_s{k}") for k in range(3)]
        s1 = load(D, f"s1_logprob_{split_name}")
        rows = []
        for q in qs:
            pB, pT = vec(opB, q), vec(opT, q); ps = [vec(s, q) for s in ss]
            aB, aT = int(pB.argmax()), int(pT.argmax())
            pm = (pB + sum(ps)) / 4.0
            srt = lambda p: np.sort(p)[::-1]
            rows.append(dict(
                q=q, aB=aB, aT=aT, aM=int(pm.argmax()), pm=pm,
                agree=np.mean([int(p.argmax()) == aB for p in ps]),
                H=float(-(pm * np.log(pm + 1e-12)).sum()), pm_gap=float(pm[aT] - pm[aB]),
                pB_top=float(srt(pB)[0]), pB_mar=float(srt(pB)[0] - srt(pB)[1]) if len(pB) > 1 else 1.0,
                pT_top=float(srt(pT)[0]), pT_mar=float(srt(pT)[0] - srt(pT)[1]) if len(pT) > 1 else 1.0,
                kl=float((pB * (np.log(pB + 1e-12) - np.log(pT + 1e-12))).sum()),
                s1=float(s1[q][0] / max(1, s1[q][1])), nopt=len(pB), samp=[int(p.argmax()) for p in ps]))
        return rows
    FEATS = ["agree", "H", "pm_gap", "pB_top", "pB_mar", "pT_top", "pT_mar", "kl", "s1", "nopt"]
    X = lambda rows: np.array([[r[f] for f in FEATS] for r in rows], float)

    opB_te = load(D, "op_B_test_greedy"); g_te = gold(te)
    cB = am(opB_te, te) == g_te
    released = None
    # instrument: option argmax vs decoded BASE answers from the completed study
    base_preds = load([os.path.join(HERE, "results", "out")], "preds_BASE")
    if base_preds:
        dec = np.array([M.OPTIONS.index(M.extract(base_preds["preds"][q])) if M.extract(base_preds["preds"][q]) in M.OPTIONS else -1 for q in te])
        R["instrument_option_argmax_vs_decoded"] = float(np.mean(dec == am(opB_te, te)))

    # ---------------- Q1: Monte Carlo rationale marginal vs greedy
    rows_te_A = table(te, "test", load(D, "op_C2A_test_greedy"))
    cM = np.array([r["aM"] for r in rows_te_A]) == g_te
    mc = M.mcnemar_exact(cB, cM); d, lo, hi = M.paired_bootstrap(cB, cM)
    ident = load(D, "samples_test")
    R["diversity_test_all_identical"] = float(np.mean([len(set(ident[q])) == 1 for q in te])) if ident else None
    R["diversity_test_answer_changes"] = float(np.mean([len(set(r["samp"] + [r["aB"]])) > 1 for r in rows_te_A]))
    R["Q1"] = dict(acc_greedy=100 * cB.mean(), acc_marginal=100 * cM.mean(), delta=d, ci=[lo, hi], p=mc["p"])
    kc = {}
    for K in (0, 1, 2, 3):
        ss = [load(D, f"op_B_test_s{k}") for k in range(K)]
        pmK = {q: (vec(opB_te, q) + sum(vec(s, q) for s in ss)) / (K + 1) for q in te}
        kc[K] = 100 * float(np.mean(am(pmK, te) == g_te))
    R["K_curve_marginal_acc"] = kc

    # ---------------- Q2/Q3 per fold (gate fitted on the held-out validation half)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    folds = {}
    for fold, held in (("A", VB), ("B", VA)):
        opT_val = load(D, f"op_C2{fold}_val_heldout"); opT_te = load(D, f"op_C2{fold}_test_greedy")
        rv, rt = table(held, "val", opT_val), table(te, "test", opT_te)
        gv = gold(held)
        cBv = np.array([r["aB"] for r in rv]) == gv; cTv = np.array([r["aT"] for r in rv]) == gv
        cTt = np.array([r["aT"] for r in rt]) == g_te
        dv = cBv != cTv; dt = cB != cTt                     # exactly one of B / T right
        Xv, Xt = X(rv), X(rt); sc = StandardScaler().fit(Xv[dv])
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Xv[dv]), cTv[dv])
        pt = clf.predict_proba(sc.transform(Xt))[:, 1]
        auc_te = auroc(cTt[dt], pt[dt])
        # single-best signal (sign chosen on validation)
        best = max(((f, s, abs(auroc(cTv[dv], s * Xv[dv, i]) - 0.5)) for i, f in enumerate(FEATS) for s in (1, -1)), key=lambda t: t[2])
        fi = FEATS.index(best[0]); sv = best[1] * Xv[:, fi]; stt = best[1] * Xt[:, fi]
        thr_grid = np.unique(sv[dv]); gains = [np.sum(np.where((sv > t) & dv, cTv, cBv)) for t in thr_grid]
        thr = thr_grid[int(np.argmax(gains))] if len(thr_grid) else np.inf
        dis_t = np.array([r["aB"] != r["aT"] for r in rt])
        gate_lr = np.where(dis_t & (pt > 0.5), cTt, cB); gate_thr = np.where(dis_t & (stt > thr), cTt, cB)
        # best fixed policy alpha tuned on held-out validation
        opBv = load(D, "op_B_val_greedy"); pBv = [vec(opBv, q) for q in held]; pTv = [vec(opT_val, q) for q in held]
        alphas = np.round(np.arange(0, 1.0001, 0.05), 2)
        accv = [np.mean([int(np.argmax(al * b + (1 - al) * t)) == g for b, t, g in zip(pBv, pTv, gv)]) for al in alphas]
        al = float(alphas[int(np.argmax(accv))])
        cFix = np.array([int(np.argmax(al * vec(opB_te, q) + (1 - al) * vec(opT_te, q))) == g for q, g in zip(te, g_te)])
        ceil = 100 * float(np.mean(cB | cTt)); accB = 100 * cB.mean()
        rec = lambda c: (100 * c.mean() - accB) / (ceil - accB) if ceil > accB else float("nan")
        rec_ci = boot(lambda ix: ((cB[ix] | cTt[ix]).mean() > cB[ix].mean() and
                                  (gate_lr[ix].mean() - cB[ix].mean()) / ((cB[ix] | cTt[ix]).mean() - cB[ix].mean())) or 0.0, len(te), n=2000)
        folds[fold] = dict(
            n_val_disagree=int(dv.sum()), n_test_disagree=int(dt.sum()), auroc_val_in_sample=auroc(cTv[dv], clf.predict_proba(sc.transform(Xv[dv]))[:, 1]),
            auroc_test=auc_te, go=bool(auc_te >= 0.60), best_signal=best[0], best_signal_sign=best[1],
            auroc_test_best_signal=auroc(cTt[dt], stt[dt]), acc_B=accB, acc_T=100 * cTt.mean(), ceiling=ceil,
            fixed_alpha=al, acc_fixed=100 * cFix.mean(), acc_gate_lr=100 * gate_lr.mean(), acc_gate_thr=100 * gate_thr.mean(),
            gate_vs_B=M.mcnemar_exact(cB, gate_lr), gate_vs_fixed=M.mcnemar_exact(cFix, gate_lr),
            gate_vs_B_ci=M.paired_bootstrap(cB, gate_lr)[1:], recovery=rec(gate_lr), recovery_ci=rec_ci,
            coef={f: float(w) for f, w in zip(FEATS, clf.coef_[0])})
    R["folds"] = folds
    R["Q2_mean_auroc_test"] = float(np.mean([folds[f]["auroc_test"] for f in folds]))

    # ---------------- Q4: abstention (selective prediction for B's greedy answer)
    agree = np.array([r["agree"] for r in rows_te_A]); pBt = np.array([r["pB_top"] for r in rows_te_A])
    pm_aB = np.array([r["pm"][r["aB"]] for r in rows_te_A])
    conf_vote = agree + 1e-3 * pBt                          # vote fraction, ties broken by B's confidence (stated in report)
    q4 = dict(aurc_vote=aurc(cB, conf_vote), aurc_pm=aurc(cB, pm_aB), aurc_Btop=aurc(cB, pBt),
              ece_pm=ece(cB, pm_aB), ece_Btop=ece(cB, pBt))
    q4["aurc_diff_vote_minus_Btop_ci"] = boot(lambda ix: aurc(cB[ix], conf_vote[ix]) - aurc(cB[ix], pBt[ix]), len(te), n=2000)
    q4["aurc_diff_pm_minus_Btop_ci"] = boot(lambda ix: aurc(cB[ix], pm_aB[ix]) - aurc(cB[ix], pBt[ix]), len(te), n=2000)
    cov = {}
    for c in (1.0, 0.9, 0.8, 0.7, 0.5):
        k = int(round(c * len(te)))
        cov[c] = {"vote": 100 * cB[np.argsort(-conf_vote, kind="mergesort")[:k]].mean(),
                  "pm": 100 * cB[np.argsort(-pm_aB, kind="mergesort")[:k]].mean(),
                  "Btop": 100 * cB[np.argsort(-pBt, kind="mergesort")[:k]].mean()}
    q4["acc_at_coverage"] = cov
    R["Q4"] = q4

    # Holm across the primary family (Q1, Q3 per fold vs B, Q4 is CI-based)
    fam = {"Q1": R["Q1"]["p"], **{f"Q3_{f}_vs_B": folds[f]["gate_vs_B"]["p"] for f in folds},
           **{f"Q3_{f}_vs_fixed": folds[f]["gate_vs_fixed"]["p"] for f in folds}}
    R["holm"] = M.holm(fam)

    # ---------------- secondary: corruptions (how often each model's answer changes / follows a swapped option)
    cor = load(D, "corruptions_test"); corr_res = {}
    gen_te = dict(zip(te, json.load(open(a.gen_test))["preds"])) if a.gen_test else None
    if gen_te is None:
        cor = None
    if cor:
        for kind in cor:
            row = {}
            for mdl in ("B", "C2A", "C2B"):
                op = load(D, f"op_{mdl}_test_cor_{kind}")
                if op is None:
                    continue
                base_op = opB_te if mdl == "B" else load(D, f"op_{mdl}_test_greedy")
                a0, a1 = am(base_op, te), am(op, te)
                row[mdl] = {"acc": 100 * float(np.mean(a1 == g_te)), "answer_changed": 100 * float(np.mean(a0 != a1))}
                if kind == "swap_named":
                    from mmcot_sprint import named_options
                    orig = [named_options(P, q, gen_te[q]) for q in te]          # swap only happened where exactly one option was named
                    new = [named_options(P, q, cor[kind][q]) for q in te]
                    tgt = np.array([n[0] if len(o) == 1 and len(n) == 1 and n != o else -1 for o, n in zip(orig, new)])
                    m = tgt >= 0
                    row[mdl]["n_swapped"] = int(m.sum())
                    row[mdl]["follows_swapped_option"] = 100 * float(np.mean(a1[m] == tgt[m]))
                    row[mdl]["acc_on_swapped"] = 100 * float(np.mean(a1[m] == g_te[m]))
                    row[mdl]["acc_on_swapped_before"] = 100 * float(np.mean(a0[m] == g_te[m]))
            corr_res[kind] = row
    R["corruptions"] = corr_res
    out = os.path.join(HERE, "results", "sprint_results.json")
    json.dump(R, open(out, "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    print(json.dumps({k: R[k] for k in R if k != "pilot"}, indent=1, default=str)[:6000]); print("pilot:", R["pilot"]); print("wrote", out)


if __name__ == "__main__":
    main()
