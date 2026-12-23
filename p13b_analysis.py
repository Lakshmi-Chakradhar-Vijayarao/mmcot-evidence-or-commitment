"""PLAN_v13 Part B analysis, frozen before any Part B run.
Cross-fitted reader (p13mm_crossfit_s{0,1}) vs the PLAN_v12 MM-CoT-reader keep and corrupt arms (s0, s1; same recipe,
same released test rationales), on the Part A sets; image-blank check; PLAN_v12 measures; misread subset when rated.
   python3 p13b_analysis.py --problems problems.json --splits pid_splits.json --gen_base predictions_ans_test.json \
       [--ratings rater_audit/misread_audit_rated_rater1.csv] -> results/p13b_results.json"""
import argparse, csv, glob, json, os
import numpy as np
import rationale_interventions as RI, battery as BT, phase12 as P12, phase13 as P13
from battery_analysis import cl_boot, cl_perm
from p13a_analysis import load, label

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = {"keep": "p12mm_keep_s{}", "corrupt": "p12mm_corrupt_s{}", "crossfit": "p13mm_crossfit_s{}"}
SEEDS = [0, 1]


def f(tag, n):
    h = sorted(glob.glob(os.path.join(HERE, "results_p1[23]*", "**", f"{tag}_{n}.json"), recursive=True))
    if not h: raise FileNotFoundError(f"{tag}_{n}")
    return json.load(open(h[0]))


def main():
    ap = argparse.ArgumentParser()
    for k in ("problems", "splits", "gen_base", "ratings"): ap.add_argument("--" + k)
    a = ap.parse_args()
    P = json.load(open(a.problems)); sp = json.load(open(a.splits)); tr, te = sp["train"], sp["test"]
    gen = dict(zip(te, json.load(open(a.gen_base))["preds"]))
    meta = load("results_ri_base/out/ri_base_meta.json"); F, K = meta["F"], meta["target"]["ORIG"]
    eo = load("results_ri_base/out/ri_base_E_ONLY.json"); am = lambda d, q: int(np.argmax(d[q])); gold = lambda q: P[q]["answer"]
    R = {}
    # fold stage-1 quality and failure rule (PLAN_v13 Part B)
    oof = {}
    for k in (0, 1): oof.update(f(f"p13s1_f{k}", "rationales"))
    assert set(oof) == set(tr)
    st = {}
    for q in tr:
        parts = RI.split_mmcot(P, q, oof[q] if oof[q].startswith("Solution") else "Solution: " + oof[q])
        if parts is not None: st[q] = parts[2]
    R["stage1_oof"] = {"n": len(tr), "n_single_stated": len(st), "share_single_stated": 100 * len(st) / len(tr),
                       "stated_wrong_share": 100 * float(np.mean([st[q] != gold(q) for q in st]))}
    R["stage1_failed"] = R["stage1_oof"]["stated_wrong_share"] > 40.0
    print("stage-1 out-of-fold:", R["stage1_oof"], "FAILED" if R["stage1_failed"] else "ok")
    test = te; Fs = set(F); NAT = [q for q in F if K[q] != gold(q)]
    S = {"NAT": NAT, "NAT_EG": [q for q in NAT if am(eo, q) == gold(q)], "NAT_IMG": [q for q in NAT if P[q].get("image")],
         "FC": [q for q in F if K[q] == gold(q)], "OUT": [q for q in test if q not in Fs], "ALL": test}
    if a.ratings:
        key = json.load(open(os.path.join(HERE, "rater_audit", "misread_audit_KEY_do_not_show_rater.json")))["items"]
        lab = {key[r["item"]]["qid"]: r["label"].strip().upper() for r in csv.DictReader(open(a.ratings)) if key[r["item"]]["type"] == "NAT_IMG"}
        S["NAT_IMG_MISREAD"] = [q for q in S["NAT_IMG"] if lab.get(q) == "M"]
        R["ratings"] = {x: sum(v == x for v in lab.values()) for x in "MRNU"}
    acc = {arm: {q: np.mean([am(f(t.format(s), "test"), q) == gold(q) for s in SEEDS]) for q in test} for arm, t in ARMS.items()}
    blank = {q: np.mean([am(f(ARMS["crossfit"].format(s), "test_IMG_blank"), q) == gold(q) for s in SEEDS]) for q in test}
    fol = {arm: {q: np.mean([am(f(t.format(s), "test"), q) == K[q] for s in SEEDS]) for q in F} for arm, t in ARMS.items()}
    D = lambda x, y, qs: (lambda d, sk: {"delta": 100 * float(d.mean()), "ci": cl_boot(d, sk), "p": cl_perm(d, sk)})(
        np.array([x[q] - y[q] for q in qs], float), [P[q]["skill"] for q in qs])
    for sname, qs in S.items():
        R[sname] = {"n": len(qs), **{arm: 100 * float(np.mean([acc[arm][q] for q in qs])) for arm in ARMS},
                    "crossfit_blank": 100 * float(np.mean([blank[q] for q in qs])),
                    "d_crossfit_keep": D(acc["crossfit"], acc["keep"], qs), "d_crossfit_corrupt": D(acc["crossfit"], acc["corrupt"], qs),
                    "d_crossfit_real_blank": D(acc["crossfit"], blank, qs)}
        if sname not in ("OUT", "ALL"):
            R[sname]["follow"] = {arm: 100 * float(np.mean([fol[arm][q] for q in qs])) for arm in ARMS}
        print(sname, {k: (v if not isinstance(v, dict) or "delta" not in v else (round(v["delta"], 2), [round(x, 2) for x in v["ci"]])) for k, v in R[sname].items()})
    h, c, ac = R["NAT"]["d_crossfit_keep"], R["NAT"]["d_crossfit_corrupt"], R["ALL"]["d_crossfit_keep"]
    R["H13c"] = label(h["delta"], h["ci"], h["p"])
    R["H13d_beats_corrupt"] = bool(c["delta"] > 0 and c["ci"][0] > 0)
    R["no_accuracy_cost"] = bool(ac["ci"][0] >= -1.5 and ac["ci"][1] <= 1.5)
    R["MAKE"] = bool(R["H13c"] == "recovers" and R["H13d_beats_corrupt"] and R["no_accuracy_cost"])
    R["KILL"] = bool(abs(c["delta"]) < 3)
    gi = R["NAT_IMG"]; gain = gi["d_crossfit_keep"]["delta"]; rb = gi["d_crossfit_real_blank"]
    R["H13e_image_used"] = bool(gain > 0 and rb["delta"] >= gain / 2 and rb["ci"][0] > 0)
    # PLAN_v12 measures for crossfit vs keep (secondary)
    eng = RI.build(P, te, gen, "mmcot", seed=0); bt = BT.build_battery(P, eng); _, nt = P12.new_conditions(P, te, eng, bt)
    Fb, X, G = bt["F_b"], bt["X"], list(nt["G_WRONG"])
    pick = lambda arm, c, qs, tgt: {q: np.mean([am(f(ARMS[arm].format(s), f"ri_{c}"), q) == tgt[q] for s in SEEDS]) for q in qs}
    R["v12"] = {}
    for name, c, qs, tgt in (("S_C", "E+T_TEXT_OTHER", Fb, X), ("S_NOVEL", "N_NOVEL", Fb, X), ("G_FOLLOW", "G_WRONG", G, nt["G_WRONG"])):
        x, y = pick("crossfit", c, qs, tgt), pick("keep", c, qs, tgt)
        R["v12"][name] = {"crossfit": 100 * float(np.mean(list(x.values()))), "keep": 100 * float(np.mean(list(y.values()))), "d": D(x, y, qs)}
    print({k: R[k] for k in ("H13c", "H13d_beats_corrupt", "no_accuracy_cost", "MAKE", "KILL", "H13e_image_used")}, R["v12"])
    json.dump(R, open(os.path.join(HERE, "results", "p13b_results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
