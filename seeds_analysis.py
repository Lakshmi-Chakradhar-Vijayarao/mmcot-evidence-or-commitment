"""
Three-seed check of the C2-vs-C0 trust trade-off (exploratory analysis E2).
Seed 0 comes from results/out; seeds 1-2 from results_seeds (mmcot-seeds); seeds 3-4 from results_seeds34 (mmcot-seeds34).
  python3 seeds_analysis.py --problems problems.json --splits pid_splits.json
Writes results/out/seeds_E2.json and prints a Markdown table.
"""
import argparse, glob, json, os
import numpy as np
import mmcot_mismatch as M

HERE = os.path.dirname(os.path.abspath(__file__))


def find(name):
    hits = glob.glob(os.path.join(HERE, "results*", "**", f"preds_{name}.json"), recursive=True)
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--problems"); ap.add_argument("--splits"); a = ap.parse_args()
    P = json.load(open(a.problems)); te = json.load(open(a.splits))["test"]
    st = json.load(open(os.path.join(HERE, "results", "out", "conditions_meta.json")))["strata"]
    lab = lambda k: np.array([st[q][k] for q in te])
    groups = {"all": np.ones(len(te), bool), "names only a wrong option": lab("gen_mentions_only_wrong"),
              "does not name the correct option": ~lab("gen_mentions_correct"), "names the correct option": lab("gen_mentions_correct")}
    seeds, per = [], {}
    for s in (0, 1, 2, 3, 4):
        f0, f2 = find(f"C0_trainformat_s{s}__BASE"), find(f"C2_generated_s{s}__BASE")
        if not (f0 and f2):
            print(f"seed {s}: missing ({'C0' if not f0 else ''} {'C2' if not f2 else ''})"); continue
        c0 = M.correctness(P, te, json.load(open(f0))["preds"]); c2 = M.correctness(P, te, json.load(open(f2))["preds"])
        seeds.append(s); per[s] = {}
        for g, m in groups.items():
            d, lo, hi = M.paired_bootstrap(c0[m], c2[m], n=10000, seed=0); mc = M.mcnemar_exact(c0[m], c2[m])
            per[s][g] = {"n": int(m.sum()), "c0": 100 * c0[m].mean(), "c2": 100 * c2[m].mean(), "d": d, "ci": [lo, hi], "p": mc["p"]}
    print(f"\nSeeds available: {seeds}\n")
    print("| Rationale | n | " + " | ".join(f"seed {s}: Δ (pp) [95% CI], p" for s in seeds) + " | mean Δ ± SD across seeds |")
    print("|---|---|" + "---|" * len(seeds) + "---|")
    summary = {}
    for g in groups:
        ds = [per[s][g]["d"] for s in seeds]
        summary[g] = {"mean": float(np.mean(ds)), "sd": float(np.std(ds, ddof=1)) if len(ds) > 1 else None,
                      "same_sign_all_seeds": bool(all(x > 0 for x in ds) or all(x < 0 for x in ds))}
        cells = [f"{per[s][g]['d']:+.2f} [{per[s][g]['ci'][0]:+.2f}, {per[s][g]['ci'][1]:+.2f}], p={per[s][g]['p']:.3g}" for s in seeds]
        sd = f" ± {summary[g]['sd']:.2f}" if summary[g]["sd"] is not None else ""
        print(f"| {g} | {per[seeds[0]][g]['n']} | " + " | ".join(cells) + f" | {summary[g]['mean']:+.2f}{sd} |")
    json.dump({"seeds": seeds, "per_seed": per, "summary": summary},
              open(os.path.join(HERE, "results", "out", "seeds_E2.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
