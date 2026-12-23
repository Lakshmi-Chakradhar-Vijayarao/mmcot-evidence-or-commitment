"""PLAN_v8 analysis (frozen before the run): Qwen2-VL-2B-Instruct under the Part III profile and the PLAN_v5 battery.
   python3 vlm_analysis.py --problems problems.json --splits pid_splits.json
Reads results_vlm/**/{ri_vlm_*, vlm_orig_all, vlm_rationales, vlm_meta}.json and results_bt_vlm/ (a link to results_vlm,
so that battery_analysis.analyse("vlm") finds bt_vlm_*). Writes results/vlm_results.json."""
import argparse, glob, json, os
import numpy as np
import rationale_interventions as RI
import battery_analysis as BA
from battery_analysis import cl_boot, cl_perm

HERE = os.path.dirname(os.path.abspath(__file__))


def find(name):
    h = glob.glob(os.path.join(HERE, "results_vlm", "**", name + ".json"), recursive=True)
    return json.load(open(h[0])) if h else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--problems"); ap.add_argument("--splits"); a = ap.parse_args()
    P = json.load(open(a.problems)); te = json.load(open(a.splits))["test"]
    rats = find("vlm_rationales"); meta = find("vlm_meta")
    eng = RI.build(P, te, rats, "vlm", seed=0)
    assert eng["F"] == meta["F"], "factorial set differs from the run"
    R = {"parse_rate": meta["parse_rate"], "coverage": eng["coverage"]}
    probs = {c: find(f"ri_vlm_{c}") for c in list(eng["cond"]) + ["NONE", "NO_IMAGE", "IMG_SWAP"]}
    probs = {c: v for c, v in probs.items() if v}
    orig = probs["ORIG"]; tg = eng["target"]["ORIG"]
    R["instrument_prefill_follows_own_letter"] = float(np.mean([int(np.argmax(orig[q])) == tg[q] for q in eng["F"]]))
    R["valid"] = R["instrument_prefill_follows_own_letter"] >= 0.90
    print(f"parse rate {R['parse_rate']:.3f} | coverage {R['coverage']:.3f} | prefill instrument {R['instrument_prefill_follows_own_letter']:.3f} | valid {R['valid']}")
    acc = lambda c, qs: 100 * float(np.mean([int(np.argmax(probs[c][q])) == P[q]["answer"] for q in qs if q in probs[c]]))
    R["acc_all"] = {c: acc(c, te) for c in ("NONE", "NO_IMAGE") if c in probs}
    res, prof = RI.profile(P, te, {c: v for c, v in probs.items() if c in eng["cond"] or c == "NONE"}, eng)
    R["conditions"] = res; R["profile"] = prof
    print("regime (PLAN_v3 rules):", prof["regime"], {k: (round(v.get('delta', v.get('value', 0)), 2) if isinstance(v, dict) else v) for k, v in prof.items() if k in ("U_E", "S_C", "CR", "I_R", "I_R_none")})
    # P8.1
    R["P8.1_not_commitment"] = bool(prof["S_C"]["value"] < 50)
    # P8.3 image use on image questions (paired, ORIG vs NO_IMAGE / IMG_SWAP)
    img_q = [q for q in te if P[q]["image"] and q in probs.get("NO_IMAGE", {}) and q in probs.get("IMG_SWAP", {})]
    sk = [P[q]["skill"] for q in img_q]
    base_ = find("vlm_orig_all")
    if base_:
        cb = np.array([int(np.argmax(base_[q])) == P[q]["answer"] for q in img_q], float)
        for c in ("NO_IMAGE", "IMG_SWAP"):
            cc = np.array([int(np.argmax(probs[c][q])) == P[q]["answer"] for q in img_q], float); d = cb - cc
            R[f"P8.3_{c}"] = {"n": len(img_q), "acc_orig": 100 * cb.mean(), "acc_cond": 100 * cc.mean(), "drop": 100 * d.mean(),
                              "ci_skill": cl_boot(d, sk), "p_perm": cl_perm(d, sk)}
            print(f"P8.3 {c}: image questions {len(img_q)}  ORIG {100*cb.mean():.1f} -> {100*cc.mean():.1f}  drop {100*d.mean():+.1f} {[round(x,1) for x in R[f'P8.3_{c}']['ci_skill']]}")
        R["acc_all"]["ORIG_all"] = 100 * float(np.mean([int(np.argmax(base_[q])) == P[q]["answer"] for q in te]))
    # battery with the PLAN_v5 frozen rules (descriptive comparison with MM-CoT)
    R["battery"] = BA.analyse("vlm", P)
    json.dump(R, open(os.path.join(HERE, "results", "vlm_results.json"), "w"), indent=1, default=float)
    print("wrote results/vlm_results.json")


if __name__ == "__main__":
    main()
