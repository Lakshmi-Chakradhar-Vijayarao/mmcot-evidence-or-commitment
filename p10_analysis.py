"""PLAN_v10 analysis, frozen before the runs: does a direct-answer model (no rationale) trained with the paper's full
20-epoch recipe match the released two-stage MM-CoT pipeline?
   python3 p10_analysis.py --problems problems.json --splits pid_splits.json   -> results/p10_results.json
Inputs: results_p10*/**/iap20_{base,large}_s{seed}_{test,val,train_log}.json (PLAN_v10 runs);
        results_iap/out/mm_{base,large}_test.json (released pipeline, per-question option probabilities);
        PLAN_v4/v6 10-epoch IAP test files (secondary)."""
import argparse, glob, json, os
import numpy as np
from battery_analysis import cl_boot, cl_perm

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = {"base": [0, 1, 2], "large": [0]}
PAPER_W_O_TWO_STAGE = {"base": 82.62, "large": 84.56}          # MM-CoT Table 6, "w/o Two-Stage Framework"


def find(name, pat="results_p10*"):
    for d in sorted(glob.glob(os.path.join(HERE, pat))):
        h = glob.glob(os.path.join(d, "**", name + ".json"), recursive=True)
        if h: return json.load(open(h[0]))
    return None


def label(delta, ci):
    if delta >= -1.0: return "no detectable rationale benefit (direct answer within 1 pp of, or above, the pipeline)"
    if delta <= -3.0 and ci[1] < 0: return "rationale helps (pipeline at least 3 pp above direct answer)"
    return "inconclusive"


def main():
    ap = argparse.ArgumentParser()
    for k in ("problems", "splits"): ap.add_argument("--" + k)
    a = ap.parse_args()
    P = json.load(open(a.problems)); te = json.load(open(a.splits))["test"]; sk = [P[q]["skill"] for q in te]
    corr = lambda d: np.array([int(np.argmax(d[q])) == P[q]["answer"] for q in te], float)
    R = {}
    for size, seeds in SEEDS.items():
        pipe = corr(find(f"mm_{size}_test", "results_iap"))
        r = {"pipeline_acc": 100 * pipe.mean(), "paper_w_o_two_stage": PAPER_W_O_TWO_STAGE[size], "seeds": {}}
        ok = []
        for s in seeds:
            tag = f"iap20_{size}_s{s}"; log, test = find(f"{tag}_train_log"), find(f"{tag}_test")
            if log is None or test is None or find(f"{tag}_done") is None:
                r["seeds"][s] = {"status": "missing or incomplete"}; continue
            best = log["best"]; failed = best["acc"] < 75
            c = corr(test)
            r["seeds"][s] = {"val_best": best["acc"], "best_epoch": best["epoch"], "test_acc": 100 * c.mean(),
                             "delta_vs_pipeline": 100 * (c - pipe).mean(), "excluded_failed_training": failed,
                             "val_hist": log["val_hist"], "sessions": log.get("sessions")}
            if not failed: ok.append(c)
        if len(ok) < len(seeds):
            r["H10"] = {"label": f"not analysable ({len(ok)} of {len(seeds)} seeds usable)"}
            if ok: r["H10"]["partial_delta"] = float(np.mean([100 * (c - pipe).mean() for c in ok]))
        else:
            mean_c = np.mean(ok, axis=0); d = mean_c - pipe
            delta, ci, p = 100 * d.mean(), cl_boot(d, sk), cl_perm(d, sk)
            r["H10"] = {"delta": delta, "ci_skill": ci, "p_cluster_perm": p, "label": label(delta, ci),
                        "direct_acc_mean": 100 * mean_c.mean(),
                        "seed_sd": float(np.std([100 * c.mean() for c in ok], ddof=1)) if len(ok) > 1 else None}
        R[size] = r
        print(size, json.dumps(r.get("H10"), default=float), {s: v.get("test_acc") for s, v in r["seeds"].items()})
    # secondary: 20 vs 10 epochs at base (PLAN_v4 seed 0, PLAN_v6 seeds 1-2), per seed, paired
    ten = {0: find("iap_test", "results_iap"), 1: find("iap_s1_test", "results_p6_iap_s12"), 2: find("iap_s2_test", "results_p6_iap_s12")}
    R["secondary_20_vs_10_epochs_base"] = {}
    for s, t10 in ten.items():
        t20 = find(f"iap20_base_s{s}_test")
        if t10 and t20:
            d = corr(t20) - corr(t10)
            R["secondary_20_vs_10_epochs_base"][s] = {"delta": 100 * d.mean(), "ci_skill": cl_boot(d, sk)}
    print("20 vs 10 epochs (base):", R["secondary_20_vs_10_epochs_base"])
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(R, open(os.path.join(HERE, "results", "p10_results.json"), "w"), indent=1, default=float)
    print("wrote results/p10_results.json")


if __name__ == "__main__":
    main()
