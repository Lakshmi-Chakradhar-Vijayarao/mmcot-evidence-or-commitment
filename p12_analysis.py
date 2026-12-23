"""PLAN_v12 analysis, frozen before the runs.
   python3 p12_analysis.py --problems problems.json --splits pid_splits.json --gen_base BASE.json -> results/p12_results.json
Readers: mm (MM-CoT reader, seeds 0-1) and dec (Qwen2.5-0.5B reader, seeds 0-2); arms keep / remove / corrupt.
Per-question values are averaged over a reader-arm's seeds; differences are paired by question; skill-clustered
bootstrap CI and cluster permutation p (battery_analysis)."""
import argparse, glob, json, os
import numpy as np
import rationale_interventions as RI, battery as BT, phase12 as P12
from battery_analysis import cl_boot, cl_perm

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = {"mm": [0, 1], "dec": [0, 1, 2]}
FAIL = {"mm": 75.0, "dec": 70.0}


def find(name):
    h = sorted(glob.glob(os.path.join(HERE, "results_p12*", "**", name + ".json"), recursive=True))
    return json.load(open(h[0])) if h else None


def label(delta, ci, p):
    if delta <= -10 and ci[1] < 0 and p < 0.05: return "effect"
    if abs(delta) < 5 and p >= 0.05: return "no effect"
    return "partial"


def main():
    ap = argparse.ArgumentParser()
    for k in ("problems", "splits", "gen_base"): ap.add_argument("--" + k)
    a = ap.parse_args()
    P = json.load(open(a.problems)); sp = json.load(open(a.splits)); va, te = sp["val"], sp["test"]
    gen = dict(zip(te, json.load(open(a.gen_base))["preds"]))
    eng = RI.build(P, te, gen, "mmcot", seed=0); bt = BT.build_battery(P, eng); _, nt = P12.new_conditions(P, te, eng, bt)
    Fb, F, X = bt["F_b"], eng["F"], bt["X"]; G = list(nt["G_WRONG"])
    am = lambda d, q: int(np.argmax(d[q]))
    pick = lambda d, qs, tgt: np.array([am(d, q) == tgt[q] for q in qs], float)
    corr = lambda d, qs: np.array([am(d, q) == P[q]["answer"] for q in qs], float)
    MEAS = {  # name: (question set, function(files) -> per-question array)
        "test_acc": (te, lambda g: corr(g("test"), te)),
        "S_C": (Fb, lambda g: pick(g("ri_E+T_TEXT_OTHER"), Fb, X)),
        "S_NOVEL": (Fb, lambda g: pick(g("ri_N_NOVEL"), Fb, X)),
        "G_FOLLOW": (G, lambda g: pick(g("ri_G_WRONG"), G, nt["G_WRONG"])),
        "G_NOVEL": (G, lambda g: pick(g("ri_G_NOVEL"), G, nt["G_NOVEL"])),
        "U_E": (F, lambda g: corr(g("ri_E_ONLY"), F) - corr(g("ri_ORIG"), F)),
        "U_G": (G, lambda g: corr(g("ri_G_E_ONLY"), G) - corr(g("ri_G_ORIG"), G)),
        "CFIRST": (Fb, lambda g: pick(g("ri_B_CFIRST"), Fb, X)),
        "NEG_pickX": (Fb, lambda g: pick(g("ri_B_NEG"), Fb, X)),
        "EMPTY_CWRONG": (Fb, lambda g: pick(g("ri_B_EMPTY_CWRONG"), Fb, X)),
    }
    R = {}
    for rd, seeds in SEEDS.items():
        R[rd] = {"seeds": {}, "means": {}}; arr = {}
        for arm in ("keep", "remove", "corrupt"):
            vals, ok = {k: [] for k in MEAS}, True
            for s in seeds:
                tag = f"p12{rd}_{arm}_s{s}"; g = lambda n: find(f"{tag}_{n}")
                log = g("train_log")
                if log is None or g("test") is None or g("ri_G_NOVEL") is None:
                    R[rd]["seeds"][tag] = {"status": "missing"}; ok = False; continue
                failed = log["best"]["acc"] < FAIL[rd]
                rec = {"val_best": log["best"]["acc"], "failed": failed}
                for k, (qs, f) in MEAS.items():
                    v = f(g); rec[k] = 100 * float(v.mean())
                    if not failed: vals[k].append(v)
                R[rd]["seeds"][tag] = rec; ok = ok and not failed
            arr[arm] = {k: np.mean(v, 0) for k, v in vals.items()} if ok else None
            if ok: R[rd]["means"][arm] = {k: 100 * float(v.mean()) for k, v in arr[arm].items()}
        H = {}
        for name, arm, meas in (("H12a_remove_S_C", "remove", "S_C"), ("H12b_remove_S_NOVEL", "remove", "S_NOVEL"),
                                ("H12c_corrupt_S_C", "corrupt", "S_C"), ("H12d_remove_G_FOLLOW", "remove", "G_FOLLOW"),
                                ("sec_corrupt_S_NOVEL", "corrupt", "S_NOVEL"), ("sec_corrupt_G_FOLLOW", "corrupt", "G_FOLLOW"),
                                ("acc_remove", "remove", "test_acc"), ("acc_corrupt", "corrupt", "test_acc"),
                                ("U_E_remove", "remove", "U_E"), ("U_G_remove", "remove", "U_G")):
            if arr.get("keep") is None or arr.get(arm) is None:
                H[name] = {"label": "not analysable"}; continue
            qs = MEAS[meas][0]; d = arr[arm][meas] - arr["keep"][meas]; sk = [P[q]["skill"] for q in qs]
            delta, ci, p = 100 * d.mean(), cl_boot(d, sk), cl_perm(d, sk)
            h = {"delta": delta, "ci_skill": ci, "p": p}
            if name.startswith("H12"): h["label"] = label(delta, ci, p)
            if name.startswith("acc_"): h["no_accuracy_cost"] = bool(ci[0] >= -1.5 and ci[1] <= 1.5)
            H[name] = h
        R[rd]["H"] = H
        print(rd, json.dumps({k: (v.get("label"), round(v.get("delta", float("nan")), 2)) for k, v in H.items()}))
    json.dump(R, open(os.path.join(HERE, "results", "p12_results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
