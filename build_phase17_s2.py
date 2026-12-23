"""Builds the PLAN_v17 stage-2 notebooks p17_{keep,Rnat,Rfix}_s{0,1}.ipynb (frozen in the stage-2 amendment).
Input dataset <acct>/mmcot-p17-inputs: p17s1_full_rationales.json (val + test rationales of the full stage-1 model) and
p17s1_f{0,1}_rationales.json (out-of-fold training rationales). The arm's training rationales are built inside the
job by phase17.arm_rationales (deterministic), so every arm reads the same input files."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
import build_phase17 as B   # reuses its cells (and rebuilds the stage-1 notebooks identically)

JOB = r'''import glob, json
def one(pat):
    h = glob.glob(f"/kaggle/input/**/{pat}", recursive=True); assert len(h) == 1, (pat, h); return json.load(open(h[0]))
full = one("p17s1_full_rationales.json"); oof = {**one("p17s1_f0_rationales.json"), **one("p17s1_f1_rationales.json")}
assert set(oof) == set(S["train"]), (len(oof), len(S["train"]))
C = F.ctx(P, S, feats, name_map, T5ForMultimodalGeneration, AutoTokenizer,
          gen_val={q: full[q] for q in S["val"]}, gen_test={q: full[q] for q in S["test"]})
rats, st = F.arm_rationales("__ARM__", P, S["train"], oof); print("arm __ARM__", st, flush=True)
json.dump(st, open(f"{OUT}/p17___ARM___s__SEED___arm_stats.json", "w"))
print(F.s2("__ARM__", __SEED__, C, OUT, rats))
'''
for arm in ("keep", "Rnat", "Rfix"):
    for s in (0, 1):
        name = f"p17_{arm}_s{s}"
        out = [B.md(f"# PLAN_v17 (M3CoT replication): stage 2, arm {arm}, seed {s}\nKaggle: GPU, Internet on. Run all."),
               B.cells[1], B.cells[2], B.code(B.SETUP3)] + [B.wf(m) for m in B.MODS] + \
              [B.code(B.LOAD), B.code(JOB.replace("__ARM__", arm).replace("__SEED__", str(s)))]
        nb = dict(B.src); nb["cells"] = out
        json.dump(nb, open(os.path.join(HERE, f"{name}.ipynb"), "w"), indent=1); print("wrote", name)
