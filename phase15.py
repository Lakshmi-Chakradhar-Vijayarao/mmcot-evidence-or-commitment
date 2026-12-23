"""phase15.py: PLAN_v15 Part B. Reuses the frozen PLAN_v13 cross-fitted reader trainer (phase13.s2) unchanged.
The only change is the training-question set: one of three fixed-size arms (results_p13s1/p15_arms.json) that differ
only in how many training rationales state a wrong option (R0 0%, Rhalf ~11%, Rnat ~19%). All arms use out-of-fold
stage-1 rationales in the test-time format. Outputs are renamed p15_<arm>_s<seed>_*; the fp16 weights are deleted."""
import glob, os
import phase13 as P13


def run(arm, seed, C, OUT, oof, arms, device="cuda", score_bs=32):
    qs = arms["arms"][arm]
    assert len(qs) == arms["N"] and set(qs) <= set(oof) and set(qs) <= set(C["tr"]), arm
    C2 = dict(C); C2["tr"] = list(qs)
    P13.s2(seed, C2, OUT, {q: oof[q] for q in qs}, device=device, score_bs=score_bs)
    old = f"p13mm_crossfit_s{seed}_"; new = f"p15_{arm}_s{seed}_"
    for f in glob.glob(os.path.join(OUT, old + "*")):
        if f.endswith("weights_fp16.pt"): os.remove(f); continue
        os.rename(f, f.replace(old, new))
    return sorted(os.listdir(OUT))
