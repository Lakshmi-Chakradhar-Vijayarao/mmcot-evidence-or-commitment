"""PLAN_v11 Part A: builds the Z4 replication notebooks p9b_z4_r10_s1.ipynb and p9b_z4_r10_s2.ipynb.
Identical to p9_z4_r10.ipynb (frozen in PLAN_v9) except the seed passed to phase9.run (1 and 2), matching the seeds
of the rate-0 arm (PLAN_v6 RMC seeds 1 and 2). phase9.py itself is unchanged."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = json.load(open(os.path.join(HERE, "iap.ipynb"))); cells = src["cells"]
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
wf = lambda n: code(f"%%writefile /kaggle/working/{n}\n" + open(os.path.join(HERE, n)).read())
assert "".join(cells[4]["source"]).startswith("%%writefile /kaggle/working/mmcot_mismatch.py")
JOB = r'''import importlib, mmcot_sprint as SP, rationale_interventions as RI, battery as BT, phase6 as P6, phase9 as P9
for m_ in (M, SP, RI, BT, P6, P9): importlib.reload(m_)
C = dict(P=P, tr=tr, va=va, te=te, feats=feats, name_map=name_map, gen_val=gen_val, gen_test=gen_test,
         T5=T5ForMultimodalGeneration, Tok=AutoTokenizer)
del model; gc.collect(); torch.cuda.empty_cache()
P9.run(1.0, C, OUT, seed=__SEED__, device=DEV, score_bs=BS)
print(sorted(os.listdir(OUT)))
'''
for seed in (1, 2):
    name = f"p9b_z4_r10_s{seed}"
    out = [{"cell_type": "markdown", "metadata": {}, "source": f"# PLAN_v11 (Z4 replication): removal rate 1.0, seed {seed}\nPre-registered in PLAN_v11.md. Kaggle: GPU, Internet on. Run all."},
           cells[1], cells[2], cells[3], wf("mmcot_mismatch.py"), cells[5], cells[6]] + \
          [wf(m) for m in ("mmcot_sprint.py", "rationale_interventions.py", "battery.py", "phase6.py", "phase9.py")] + \
          [code(JOB.replace("__SEED__", repr(seed)))]
    nb = dict(src); nb["cells"] = out
    json.dump(nb, open(os.path.join(HERE, f"{name}.ipynb"), "w"), indent=1); print("wrote", name)
