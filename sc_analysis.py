"""PLAN_v7 analysis (frozen before the run): K = 10 self-consistency vs the rationale-free blend as abstention signals.
   python3 sc_analysis.py --problems problems.json --splits pid_splits.json
All signals rank the SAME answers (MM-CoT base greedy answers aB). Writes results/sc_results.json."""
import argparse, glob, json, os
import numpy as np
from battery_analysis import cl_boot
from iap_analysis import arr, mix, acc_at
from phase7 import aurc, scores

HERE = os.path.dirname(os.path.abspath(__file__))


def find(name, pat):
    for d in sorted(glob.glob(os.path.join(HERE, pat))):
        h = glob.glob(os.path.join(d, "**", name + ".json"), recursive=True)
        if h: return json.load(open(h[0]))
    return None


def paired_aurc_ci(c, s1, s2, clusters, B=5000, seed=0):
    """Skill-clustered bootstrap CI of AURC(s1) - AURC(s2) on the same answers."""
    rng = np.random.default_rng(seed); c, s1, s2 = map(np.asarray, (c, s1, s2))
    by = {}
    for i, k in enumerate(clusters): by.setdefault(k, []).append(i)
    groups = list(by.values()); out = []
    for _ in range(B):
        ix = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        out.append(aurc(c[ix], s1[ix]) - aurc(c[ix], s2[ix]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--problems"); ap.add_argument("--splits"); a = ap.parse_args()
    P = json.load(open(a.problems)); te = json.load(open(a.splits))["test"]; sk = [P[q]["skill"] for q in te]
    gt, st, sel = find("sc_greedy_test", "results_p7*"), find("sc_test", "results_p7*"), find("sc_temperature_selection", "results_p7*")
    mt, it = find("mm_base_test", "results_iap"), find("iap_test", "results_iap")
    iapres = json.load(open(os.path.join(HERE, "results", "iap_results.json"))); w = iapres["base"]["H7.3"]["w"]
    R = {"T_star": sel["T_star"], "temperature_selection": sel["by_T"], "blend_w": w}
    aB = {q: int(np.argmax(gt[q])) for q in te}
    R["greedy_matches_partIV"] = float(np.mean([aB[q] == int(np.argmax(mt[q])) for q in te]))
    c, pm10, vote10 = scores(P, te, gt, st["probs"])
    _, pm3, vote3 = scores(P, te, gt, st["probs"][:3])
    pmix = mix(arr(mt, te), arr(it, te), w); blend = [pmix[i][aB[q]] for i, q in enumerate(te)]
    own = [gt[q][aB[q]] for q in te]
    sig = {"blend (one IAP pass)": blend, "SC pm K=10": pm10, "SC vote K=10": vote10, "SC pm K=3 (same T)": pm3, "MM-CoT own confidence": own}
    cc = np.array(c, float)
    R["signals"] = {k: {"aurc": aurc(cc, v), "acc_at_80": acc_at(cc.astype(bool), np.array(v), 0.8), "acc_at_90": acc_at(cc.astype(bool), np.array(v), 0.9)} for k, v in sig.items()}
    for k, v in R["signals"].items(): print(f"  {k:24s} AURC {v['aurc']:.4f}  acc@80 {v['acc_at_80']:.2f}  acc@90 {v['acc_at_90']:.2f}")
    d = aurc(cc, blend) - aurc(cc, pm10); ci = paired_aurc_ci(cc, blend, pm10, sk)
    lab = "blend better" if ci[1] < 0 else "SC better" if ci[0] > 0 else "no detectable difference"
    R["H8"] = {"aurc_blend_minus_sc10": d, "ci_skill": ci, "label": lab}
    d2 = aurc(cc, blend) - aurc(cc, vote10); R["H8_vote"] = {"aurc_blend_minus_vote10": d2, "ci_skill": paired_aurc_ci(cc, blend, vote10, sk)}
    print("H8 (primary):", R["H8"]); print("  vs vote:", R["H8_vote"])
    # cost
    gen_tok = np.mean([sum(st["gen_tokens"][q]) for q in te]); log = find("iap_train_log", "results_iap")
    R["cost"] = {"SC_K10_generated_tokens_per_question": float(gen_tok), "SC_K10_test_seconds": st["seconds"],
                 "SC_answer_stage_passes_per_question": 11, "IAP_answer_stage_passes_per_question": 1,
                 "IAP_training_seconds": (log or {}).get("seconds") or 10418.0,
                 "note": "SC: K long stage-1 generations + K+1 answer-stage scorings per question; IAP: 1 short scoring per question after one training run."}
    print("cost:", R["cost"])
    p2 = [find(f"op_B_test_s{k}", "results_sprintA") for k in range(3)]
    if all(p2) and abs(sel["T_star"] - 1.0) < 1e-9:
        R["partII_reproduced_first3"] = float(np.mean([np.allclose(p2[k][q], st["probs"][k][q], atol=1e-3) for k in range(3) for q in te]))
        print("first 3 samples reproduce Part II:", R["partII_reproduced_first3"])
    json.dump(R, open(os.path.join(HERE, "results", "sc_results.json"), "w"), indent=1, default=float)
    print("wrote results/sc_results.json")


if __name__ == "__main__":
    main()
