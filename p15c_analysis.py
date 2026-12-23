"""PLAN_v15 Part C (H15c), frozen before running: fallback decomposition of NAT accuracy for every MM-CoT reader.
   python3 p15c_analysis.py --problems data_sqa/problems.json -> results/p15c_results.json"""
import argparse, glob, json, os, re
import numpy as np
from battery_analysis import cl_boot
from p13a_analysis import load

HERE = os.path.dirname(os.path.abspath(__file__))


def probs_files(tag, seeds):
    out = []
    for s in seeds:
        h = sorted(glob.glob(os.path.join(HERE, "results*", "out", f"{tag.format(s)}_test.json")))
        if len(h) != 1: raise FileNotFoundError((tag, s, h))
        d = json.load(open(h[0])); out.append({q: int(np.argmax(v)) for q, v in d.items()})
    return out


def text_files(tag, seeds):
    out = []
    for s in seeds:
        h = sorted(glob.glob(os.path.join(HERE, "results*", "out", f"preds_{tag}_s{s}__BASE.json")))
        if len(h) != 1: raise FileNotFoundError((tag, s, h))
        P = json.load(open(h[0]))["preds"]; m = {}
        for q, t in P.items():
            g = re.search(r"\(([A-E])\)", t); m[q] = ord(g.group(1)) - 65 if g else -1
        out.append(m)
    return out


READERS = {
    "keep": lambda: probs_files("p12mm_keep_s{}", [0, 1]),
    "remove": lambda: probs_files("p12mm_remove_s{}", [0, 1]),
    "corrupt": lambda: probs_files("p12mm_corrupt_s{}", [0, 1]),
    "crossfit": lambda: probs_files("p13mm_crossfit_s{}", [0, 1]),
    "C0": lambda: text_files("C0_trainformat", range(5)),
    "C2": lambda: text_files("C2_generated", range(5)),
    "Z4_r1.0": lambda: probs_files("z4_r1.0_s{}", [0, 1, 2]),
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--problems"); a = ap.parse_args()
    P = json.load(open(a.problems))
    meta = load("results_ri_base/out/ri_base_meta.json"); F, K = meta["F"], meta["target"]["ORIG"]
    NAT = [q for q in F if K[q] != P[q]["answer"]]; IMG = [q for q in NAT if P[q].get("image")]
    iap = [{q: int(np.argmax(v)) for q, v in json.load(open(f"{HERE}/results_p10_base_s{s}/out/iap20_base_s{s}_test.json")).items()}
           for s in (0, 1, 2)]
    p = {q: np.mean([d[q] == P[q]["answer"] for d in iap]) for q in NAT}
    maj = {q: max(set(d[q] for d in iap), key=[d[q] for d in iap].count) for q in NAT}
    R = {"n_NAT": len(NAT), "n_NAT_IMG": len(IMG), "readers": {}}
    for name, fn in READERS.items():
        S = fn(); r = {}
        for setname, qs in (("NAT", NAT), ("NAT_IMG", IMG)):
            sk = [P[q]["skill"] for q in qs]
            dep = np.array([np.mean([s[q] != K[q] for s in S]) for q in qs])
            cor = np.array([np.mean([s[q] == P[q]["answer"] for s in S]) for q in qs])
            pi = np.array([p[q] for q in qs]); resid = cor - dep * pi
            agree = [s[q] == maj[q] for s in S for q in qs if s[q] != K[q]]
            ci = cl_boot(resid, sk); n_dep = float(dep.sum())
            lab = ("too few departures" if n_dep < 10 else "exceeds fallback" if ci[0] > 0
                   else "below fallback" if ci[1] < 0 else "fallback explains")
            r[setname] = {"observed_acc": 100 * cor.mean(), "predicted_acc": 100 * (dep * pi).mean(),
                          "residual": 100 * resid.mean(), "ci": [float(c) for c in ci], "departure_rate": 100 * dep.mean(),
                          "departures_expected_n": n_dep, "dep_agree_with_IAP20_majority": 100 * float(np.mean(agree)) if agree else None,
                          "label": lab}
        R["readers"][name] = r
        print(name, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r["NAT"].items() if k != "ci"},
              [round(c, 1) for c in r["NAT"]["ci"]])
    R["H15c"] = R["readers"]["crossfit"]["NAT"]["label"]
    json.dump(R, open(os.path.join(HERE, "results", "p15c_results.json"), "w"), indent=1, default=float)
    print("H15c (crossfit):", R["H15c"])


if __name__ == "__main__":
    main()
