"""EXPLORATORY (29 Dec 2026; Paper 0 v3, Appendix E): paired real-minus-blank image contrast for the M3CoT
readers on NAT, skill-clustered, using the frozen p17 outputs. Not pre-registered. Mirrors p17_analysis.py."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
import phase17 as PH
from battery_analysis import cl_boot, cl_perm
from p17_analysis import probs
D = json.load(open("data_m3cot/m3cot_P.json")); P, S = D["P"], D["S"]; gold = lambda q: P[q]["answer"]
full = json.load(open("results_p17s1_full/p17s1_full_rationales.json"))
Ke = {q: st[2] for q in S["test"] for st in [PH.stated(P, q, full[q])] if st is not None}
F = sorted(Ke); NAT = [q for q in F if Ke[q] != gold(q)]; FC = [q for q in F if Ke[q] == gold(q)]
out = {"n_NAT": len(NAT)}
for k in ("Rnat", "Rfix"):
    real = [{q: int(np.argmax(v)) for q, v in d.items()} for d in probs(f"p17_{k}_s{{}}", "test")]
    blank = [{q: int(np.argmax(v)) for q, v in d.items()} for d in probs(f"p17_{k}_s{{}}", "test_IMG_blank")]
    acc = lambda A, q: np.mean([s[q] == gold(q) for s in A])
    for setname, qs in (("NAT", NAT),):
        d = np.array([acc(real, q) - acc(blank, q) for q in qs]); sk = [P[q]["skill"] for q in qs]
        out[f"{k}_{setname}"] = {"real": 100 * float(np.mean([acc(real, q) for q in qs])), "blank": 100 * float(np.mean([acc(blank, q) for q in qs])),
                                 "real_minus_blank": 100 * float(d.mean()), "ci": cl_boot(d, sk),
                                 "p_perm": float(cl_perm(d, sk)), "n_clusters": len(set(sk))}
print(json.dumps(out, indent=1))
