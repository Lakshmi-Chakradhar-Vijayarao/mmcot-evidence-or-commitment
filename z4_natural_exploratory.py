"""EXPLORATORY (not pre-registered; prediction committed before running, 2026-11-17).
Question: does the Z4 fix help where it matters in practice, i.e. on NATURAL conflicts? These are F questions where
MM-CoT base's own generated rationale commits to a wrong option (defined as in doubts_audit_checks.py). They are
split by what the evidence alone gives MM-CoT base (E_ONLY): 'evidence->gold' (n = 46 in the audit) is where a less
dependent model could recover.
Compared on the same generated rationales (test outputs): RMC seed 0 (rate 0) vs Z4 rate 0.5 and 1.0.
PREDICTION: on evidence->gold, following the wrong commitment falls from about 93% (rate 0) to 60-80% (rate 1.0), and
accuracy rises by 10-30 pp; on all natural conflicts, the accuracy gain is smaller (< 10 pp), because most of them
have evidence that does not point to gold. Overall test accuracy is equal (known), so gains here must be offset elsewhere.
Decision rule: a rise >= 10 pp on evidence->gold with a skill-clustered CI excluding 0 -> 'the fix recovers natural
rationale errors' (the remedy framing gets a practical number); otherwise 'no detectable practical gain on natural
conflicts' (remedy stays a behavioural result only).
python3 z4_natural_exploratory.py --problems problems.json --splits pid_splits.json --gen_base preds.json"""
import argparse, collections, glob, json, os
import numpy as np
import rationale_interventions as RI
from battery_analysis import cl_boot, cl_perm

HERE = os.path.dirname(os.path.abspath(__file__))
def ld(pat):
    h = sorted(glob.glob(os.path.join(HERE, pat), recursive=True)); return json.load(open(h[0])) if h else None
ap = argparse.ArgumentParser()
for k in ("problems", "splits", "gen_base"): ap.add_argument("--" + k)
a = ap.parse_args()
P = json.load(open(a.problems)); te = json.load(open(a.splits))["test"]
gen = dict(zip(te, json.load(open(a.gen_base))["preds"])); eng = RI.build(P, te, gen, "mmcot", seed=0)
K, F = eng["target"]["ORIG"], eng["F"]; am = lambda d, q: int(np.argmax(d[q]))
eo = ld("results_ri_base/**/ri_base_E_ONLY.json")
nat = [q for q in F if K[q] != P[q]["answer"]]
eg = [q for q in nat if am(eo, q) == P[q]["answer"]]
M = {"rate 0 (RMC s0)": ld("results_p6_rmc_s0/**/rmc_s0_test.json"),
     "rate 0.5": ld("results_p9_z4_r05/**/z4_r0.5_s0_test.json"), "rate 1.0": ld("results_p9_z4_r10/**/z4_r1.0_s0_test.json")}
R = {"n_natural": len(nat), "n_evidence_gold": len(eg)}
for name, qs in (("evidence->gold", eg), ("all natural conflicts", nat)):
    R[name] = {}
    for m, d in M.items():
        R[name][m] = {"follow_wrong_commitment": 100 * np.mean([am(d, q) == K[q] for q in qs]), "acc": 100 * np.mean([am(d, q) == P[q]["answer"] for q in qs])}
    diff = np.array([am(M["rate 1.0"], q) == P[q]["answer"] for q in qs], float) - np.array([am(M["rate 0 (RMC s0)"], q) == P[q]["answer"] for q in qs], float)
    sk = [P[q]["skill"] for q in qs]
    R[name]["acc_delta_r1_minus_r0"] = {"delta": 100 * diff.mean(), "ci_skill": cl_boot(diff, sk), "p": cl_perm(diff, sk)}
    print(f"{name} (n={len(qs)}):", {m: (round(v['follow_wrong_commitment'], 1), round(v['acc'], 1)) for m, v in R[name].items() if m.startswith('rate')},
          "acc delta", round(100 * diff.mean(), 1), [round(x, 1) for x in R[name]["acc_delta_r1_minus_r0"]["ci_skill"]], "p", round(R[name]["acc_delta_r1_minus_r0"]["p"], 4))
# where is the overall accuracy offset? questions outside F, and F questions whose rationale commits correctly
for name, qs in (("F, committed correct", [q for q in F if K[q] == P[q]["answer"]]), ("outside F", [q for q in te if q not in set(F)])):
    R[name] = {m: 100 * np.mean([am(d, q) == P[q]["answer"] for q in qs]) for m, d in M.items()}; R[name]["n"] = len(qs)
    print(f"{name} (n={len(qs)}): acc", {m: round(v, 2) for m, v in R[name].items()})
g = R["evidence->gold"]["acc_delta_r1_minus_r0"]
R["label"] = "the fix recovers natural rationale errors" if g["delta"] >= 10 and g["ci_skill"][0] > 0 else "no detectable practical gain on natural conflicts"
print("label:", R["label"]); json.dump(R, open(os.path.join(HERE, "results", "z4_natural_exploratory.json"), "w"), indent=1, default=float)
