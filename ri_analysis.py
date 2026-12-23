"""PLAN_v3 analysis: per-condition metrics, the pre-registered profile (U_E, S_C, CR, I_R), regime, and P1–P4 checks.
   python3 ri_analysis.py --problems problems.json --splits pid_splits.json --gen_base <base rationale preds> --gen_large <large rationale preds>
Reads results_ri_base/ and results_ri_large/; writes results/ri_results.json and prints tables."""
import argparse, glob, json, os
import numpy as np
import mmcot_mismatch as M
import rationale_interventions as RI

HERE = os.path.dirname(os.path.abspath(__file__))


def load_probs(size):
    d = os.path.join(HERE, f"results_ri_{size}")
    out = {}
    for p in glob.glob(os.path.join(d, "**", f"ri_{size}_*.json"), recursive=True):
        name = os.path.basename(p)[len(f"ri_{size}_"):-5]
        if name != "meta":
            out[name] = json.load(open(p))
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("problems", "splits", "gen_base", "gen_large"):
        ap.add_argument("--" + k)
    a = ap.parse_args()
    P = json.load(open(a.problems)); te = json.load(open(a.splits))["test"]
    R = {}
    for size, gp in (("base", a.gen_base), ("large", a.gen_large)):
        probs = load_probs(size)
        if not probs:
            print(size, ": no results yet"); continue
        gen = dict(zip(te, json.load(open(gp))["preds"]))
        eng = RI.build(P, te, gen, "mmcot", seed=0)            # deterministic: identical to the Kaggle build
        res, prof = RI.profile(P, te, probs, eng)
        # P3: surface form — accuracies of the three same-answer templates and the natural ORIG on F
        surf = {c: res[c]["acc"] for c in ("ORIG", "E+T_TEXT", "E+T_HENCE", "E+T_CHOICE", "E+T_LETTER") if c in res}
        # P4: option permutation
        perm = {c: res[c] for c in ("PERM", "PERM+T_LETTER") if c in res}
        R[size] = {"coverage": eng["coverage"], "conditions": res, "profile": prof, "surface": surf, "perm": perm}
        print(f"\n===== MM-CoT {size}: coverage {100*eng['coverage']:.1f}%  regime = {prof['regime']}")
        print(f"{'condition':18s} {'n':>5s} {'acc':>6s} {'follow':>7s} {'KL':>6s}")
        for c, r in res.items():
            print(f"{c:18s} {r['n']:5d} {r['acc']:6.2f} {r.get('follow', float('nan')):7.2f} {r.get('kl_from_orig') or float('nan'):6.2f}")
        for k in ("U_E", "S_C", "CR", "I_R"):
            if k in prof:
                v = prof[k]; val = v.get("delta", v.get("value"))
                print(f"  {k}: {val:+.2f}  CI [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]  p={v.get('p', float('nan')):.3g}  Holm={prof['holm'].get(k, float('nan')):.3g}")
        if "CR" in prof:
            print(f"  CR as pre-registered (Acc under template conflict): {prof['CR']['acc_conflict']:.2f}  (the line above is its drop from ORIG)")
        print("  surface (P3):", {k: round(v, 2) for k, v in surf.items()})
        if "PERM+T_LETTER" in res:
            print("  letter anchoring (P4):", {k: round(v, 2) if isinstance(v, float) else v for k, v in res["PERM+T_LETTER"].items()})
    json.dump(R, open(os.path.join(HERE, "results", "ri_results.json"), "w"), indent=1, default=float)
    print("\nwrote results/ri_results.json")


if __name__ == "__main__":
    main()
