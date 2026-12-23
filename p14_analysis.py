"""PLAN_v14 analysis, frozen before any run. Reads results_p14_<bench>/**/p14_<bench>_*.json.
   python3 p14_analysis.py -> results/p14_results.json"""
import glob, json, os
import numpy as np
from battery_analysis import cl_boot, cl_perm

HERE = os.path.dirname(os.path.abspath(__file__))


def ld(b, n):
    h = sorted(glob.glob(os.path.join(HERE, f"results_p14_{b}", "**", f"p14_{b}_{n}.json"), recursive=True))
    return json.load(open(h[0])) if h else None


def rate(vals, sk):
    v = np.asarray(vals, float); return {"rate": 100 * float(v.mean()), "ci": cl_boot(v, sk), "n": len(v)}


def regime(r):
    return "commitment" if r["ci"][0] >= 50 else ("not commitment" if r["ci"][1] < 50 else "inconclusive")


def diff(a, b, sk):
    d = np.asarray(a, float) - np.asarray(b, float)
    return {"delta": 100 * float(d.mean()), "ci": cl_boot(d, sk), "p": cl_perm(d, sk), "n": len(d)}


def main():
    R = {}
    for b in ("m3cot", "mathvista"):
        meta, Q = ld(b, "meta"), ld(b, "questions")
        if meta is None: R[b] = {"status": "missing"}; continue
        R[b] = {"parse_rate": meta["parse_rate"]}
        if meta["parse_rate"] < 0.70: R[b]["status"] = "stopped: parse rate < 0.70"; continue
        am = lambda d, q: int(np.argmax(d[q])); gold = lambda q: Q[q]["answer"]; sk = lambda qs: [Q[q]["skill"] for q in qs]
        F, K, X = meta["F"], meta["target"]["ORIG"], meta["target"]["E+T_TEXT_OTHER"]
        orig, none, allr = ld(b, "ORIG"), ld(b, "NONE"), ld(b, "ORIG_ALL")
        inst = float(np.mean([am(orig, q) == K[q] for q in F])); R[b]["instrument"] = 100 * inst
        if inst < 0.90: R[b]["status"] = "stopped: prefill instrument < 90%"; continue
        FC = [q for q in F if K[q] == gold(q)]; NAT = [q for q in F if K[q] != gold(q)]
        et = ld(b, "E+T_TEXT_OTHER"); fc = [q for q in FC if q in et and q in X]
        R[b]["H14a_S_C"] = rate([am(et, q) == X[q] for q in fc], sk(fc)); R[b]["H14a"] = regime(R[b]["H14a_S_C"])
        qs = sorted(Q)
        R[b]["acc_NONE"] = rate([am(none, q) == gold(q) for q in qs], sk(qs))
        R[b]["acc_ORIG_ALL"] = rate([am(allr, q) == gold(q) for q in qs], sk(qs))
        h = diff([am(allr, q) == gold(q) for q in qs], [am(none, q) == gold(q) for q in qs], sk(qs)); R[b]["H14c_ORIG_minus_NONE"] = h
        R[b]["H14c"] = "rationale helps" if h["delta"] >= 3 and h["ci"][0] > 0 else ("rationale hurts" if h["delta"] <= -3 and h["ci"][1] < 0 else "no detectable effect")
        R[b]["NAT"] = {"n": len(NAT), "share_of_F": 100 * len(NAT) / max(1, len(F)),
                       "follow_ORIG": rate([am(orig, q) == K[q] for q in NAT], sk(NAT)) if NAT else None,
                       "acc_NONE_on_NAT": rate([am(none, q) == gold(q) for q in NAT], sk(NAT)) if NAT else None}
        noi = ld(b, "NO_IMAGE")
        d = diff([am(orig, q) == gold(q) for q in F], [am(noi, q) == gold(q) for q in F], sk(F)); R[b]["H14d_ORIG_minus_NO_IMAGE"] = d
        R[b]["H14d"] = "image used" if d["delta"] >= 3 and d["ci"][0] > 0 else "image use not shown"
        if b == "m3cot":
            gt = meta["gold_target"]["G_WRONG"]; gw, ge, go = ld(b, "G_WRONG"), ld(b, "G_E_ONLY"), ld(b, "G_ORIG"); G = sorted(gt)
            R[b]["H14b_G_FOLLOW"] = rate([am(gw, q) == gt[q] for q in G], sk(G)); R[b]["H14b"] = regime(R[b]["H14b_G_FOLLOW"])
            R[b]["acc_G_ORIG"] = rate([am(go, q) == gold(q) for q in G], sk(G)); R[b]["acc_G_E_ONLY"] = rate([am(ge, q) == gold(q) for q in G], sk(G))
        R[b]["status"] = "analysed"
        print(b, json.dumps({k: v for k, v in R[b].items()}, default=float)[:1500])
    json.dump(R, open(os.path.join(HERE, "results", "p14_results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
