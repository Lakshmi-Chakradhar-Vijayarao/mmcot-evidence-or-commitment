"""EXPLORATORY (not pre-registered), written and committed before running, 14 Dec 2026.
Image-misread subset (NAT_IMG items the user rated M on the blind sheet) for the later readers.
   python3 p13b_misread_exploratory.py --problems data_sqa/problems.json --ratings rater_audit/misread_audit_rated_rater1.csv
       -> results/p13b_misread_exploratory.json

Questions:
 1. Do the PLAN_v15 readers (keep, R0, Rhalf, Rnat, Rfix, Rdrop) recover image-misread errors like other natural errors?
 2. Does that recovery survive blanking the image (real - blank per reader)?
 3. Is recovery on misreads different from recovery on the other NAT items (NAT minus MISREAD)?
 4. How much of it does a question-only fallback predict (IAP20, 3 seeds; same formula as PLAN_v15 Part C)?
Expectations written before running:
 - Rnat on MISREAD within about 10 points of its NAT accuracy (29.9); Rfix, R0 and keep under 5.
 - Exposure (Rnat - Rfix) on MISREAD positive with CI above 0.
 - Real - blank for Rnat not significant (CI includes 0): recovery does not come from reading the image.
 - IAP20 accuracy on MISREAD at least 40, so the fallback predicts most of Rnat's recovery.
"""
import argparse, csv, json, os
import numpy as np
from battery_analysis import cl_boot, cl_perm
from p13a_analysis import load
from p15b_analysis import preds, HERE


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--problems"); ap.add_argument("--ratings")
    a = ap.parse_args()
    P = json.load(open(a.problems)); gold = lambda q: P[q]["answer"]
    meta = load("results_ri_base/out/ri_base_meta.json"); F, K = meta["F"], meta["target"]["ORIG"]
    key = json.load(open(os.path.join(HERE, "rater_audit", "misread_audit_KEY_do_not_show_rater.json")))["items"]
    lab = {key[r["item"]]["qid"]: r["label"].strip().upper() for r in csv.DictReader(open(a.ratings)) if key[r["item"]]["type"] == "NAT_IMG"}
    NAT = [q for q in F if K[q] != gold(q)]
    MIS = [q for q in NAT if P[q].get("image") and lab.get(q) == "M"]
    SETS = {"MISREAD": MIS, "NAT_not_MISREAD": [q for q in NAT if q not in set(MIS)], "NAT": NAT}
    names = {"keep": "p12mm_keep_s{}", "crossfit": "p13mm_crossfit_s{}", **{k: f"p15_{k}_s{{}}" for k in ("R0", "Rhalf", "Rnat", "Rfix", "Rdrop")}}
    arms = {k: preds(t) for k, t in names.items()}
    blank = {k: preds(t, "test_IMG_blank") for k, t in names.items() if k != "keep"}
    iap = [{q: int(np.argmax(v)) for q, v in json.load(open(f"{HERE}/results_p10_base_s{s}/out/iap20_base_s{s}_test.json")).items()} for s in (0, 1, 2)]
    acc = lambda S, q: np.mean([s[q] == gold(q) for s in S]); fol = lambda S, q: np.mean([s[q] == K[q] for s in S])
    sk = lambda qs: [P[q]["skill"] for q in qs]
    D = lambda xs, ys, qs: (lambda d: {"delta": 100 * float(d.mean()), "ci": cl_boot(d, sk(qs)), "p": cl_perm(d, sk(qs))})(
        np.array([acc(xs, q) - acc(ys, q) for q in qs], float))
    R = {"n": {k: len(v) for k, v in SETS.items()}, "acc": {}, "follow": {}, "blank": {}, "real_minus_blank": {}, "contrasts": {}}
    for k, S in arms.items():
        R["acc"][k] = {n: 100 * float(np.mean([acc(S, q) for q in qs])) for n, qs in SETS.items()}
        R["follow"][k] = {n: 100 * float(np.mean([fol(S, q) for q in qs])) for n, qs in SETS.items()}
    for k, S in blank.items():
        R["blank"][k] = 100 * float(np.mean([acc(S, q) for q in MIS]))
        R["real_minus_blank"][k] = D(arms[k], S, MIS)
    R["iap20"] = {n: 100 * float(np.mean([np.mean([d[q] == gold(q) for d in iap]) for q in qs])) for n, qs in SETS.items()}
    for name, (x, y) in {"exposure_Rnat_minus_Rfix": ("Rnat", "Rfix"), "Rnat_minus_keep": ("Rnat", "keep"),
                         "crossfit_minus_keep": ("crossfit", "keep"), "Rhalf_minus_R0": ("Rhalf", "R0")}.items():
        R["contrasts"][name] = D(arms[x], arms[y], MIS)
    pi = {q: np.mean([d[q] == gold(q) for d in iap]) for q in MIS}
    R["fallback_MISREAD"] = {}
    for k in ("Rnat", "crossfit"):
        S = arms[k]; pred = np.array([np.mean([s[q] != K[q] for s in S]) * pi[q] for q in MIS])
        res = np.array([acc(S, q) for q in MIS]) - pred
        R["fallback_MISREAD"][k] = {"observed": R["acc"][k]["MISREAD"], "predicted": 100 * float(pred.mean()),
                                    "residual": 100 * float(res.mean()), "ci": cl_boot(res, sk(MIS))}
    json.dump(R, open(os.path.join(HERE, "results", "p13b_misread_exploratory.json"), "w"), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    main()
