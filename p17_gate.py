"""PLAN_v17 stage-1 gate (G1-G3). Uses val rationales and out-of-fold train rationales only; no test labels.
   python3 p17_gate.py P_JSON FULL_RATS F0_RATS F1_RATS OUT_JSON"""
import json, sys
import phase17 as F

pj, full, f0, f1, out = sys.argv[1:6]
D = json.load(open(pj)); P, S = D["P"], D["S"]
R = json.load(open(full))
va = [q for q in S["val"]]
assert all(q in R for q in va), "missing val rationales"
st_va = {q: F.stated(P, q, R[q]) for q in va}
parsed = [q for q in va if st_va[q] is not None]
g1 = len(parsed) / len(va)
g3 = sum(st_va[q][2] == P[q]["answer"] for q in parsed) / len(parsed)

O = {}
for f in (f0, f1):
    o = json.load(open(f)); O.update({q: o[q] for q in o if q in set(S["train"])})
tr = S["train"]
assert set(O) == set(tr), f"OOF covers {len(O)} of {len(tr)} train"
st_tr = {q: F.stated(P, q, O[q]) for q in tr}
ptr = [q for q in tr if st_tr[q] is not None]
g2 = sum(st_tr[q][2] != P[q]["answer"] for q in ptr) / len(ptr)

res = {"n_val": len(va), "n_val_stated": len(parsed), "G1_val_parse": g1, "G1_pass": g1 >= 0.60,
       "n_train": len(tr), "n_train_stated": len(ptr), "train_oof_parse": len(ptr) / len(tr),
       "G2_oof_wrong_share": g2, "G2_pass": 0.10 <= g2 <= 0.70,
       "G3_val_stated_right": g3, "G3_pass": g3 >= 0.35}
res["all_pass"] = res["G1_pass"] and res["G2_pass"] and res["G3_pass"]
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))
