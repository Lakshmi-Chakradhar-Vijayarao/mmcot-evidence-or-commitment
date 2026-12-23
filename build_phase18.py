"""Builds the PLAN_v18 notebooks p18_{D19,D38}_s{0,1}.ipynb (frozen in PLAN_v18). Same inputs dataset as PLAN_v17
(<acct>/mmcot-p17-inputs). The dose arm's training rationales are built inside the job by phase18.dose_rationales
(deterministic, nested subsets, selection seed 18). Outputs are tagged p17_<arm>_s<seed>_* by phase17.s2."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
import build_phase17 as B   # reuses its cells (and rewrites the PLAN_v17 stage-1 notebooks identically; restore from git)

JOB = r'''import glob, json
import phase18 as F18
def one(pat):
    h = glob.glob(f"/kaggle/input/**/{pat}", recursive=True); assert len(h) == 1, (pat, h); return json.load(open(h[0]))
full = one("p17s1_full_rationales.json"); oof = {**one("p17s1_f0_rationales.json"), **one("p17s1_f1_rationales.json")}
assert set(oof) == set(S["train"]), (len(oof), len(S["train"]))
C = F.ctx(P, S, feats, name_map, T5ForMultimodalGeneration, AutoTokenizer,
          gen_val={q: full[q] for q in S["val"]}, gen_test={q: full[q] for q in S["test"]})
rats, st = F18.dose_rationales("__ARM__", P, S["train"], oof); print("arm __ARM__", st, flush=True)
json.dump(st, open(f"{OUT}/p17___ARM___s__SEED___arm_stats.json", "w"))
print(F.s2("__ARM__", __SEED__, C, OUT, rats))
'''
for arm in ("D19", "D38"):
    for s in (0, 1):
        name = f"p18_{arm}_s{s}"
        out = [B.md(f"# PLAN_v18 (M3CoT wrong-share dose): stage 2, arm {arm}, seed {s}\nKaggle: GPU, Internet on. Run all."),
               B.cells[1], B.cells[2], B.code(B.SETUP3)] + [B.wf(m) for m in B.MODS + ["phase18.py"]] + \
              [B.code(B.LOAD), B.code(JOB.replace("__ARM__", arm).replace("__SEED__", str(s)))]
        nb = dict(B.src); nb["cells"] = out
        json.dump(nb, open(os.path.join(HERE, f"{name}.ipynb"), "w"), indent=1); print("wrote", name)
