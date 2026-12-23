"""Builds the PLAN_v9 (Z4) Kaggle notebooks p9_z4_r05.ipynb and p9_z4_r10.ipynb from the setup cells of iap.ipynb."""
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
P9.run(__RATE__, C, OUT, seed=0, device=DEV, score_bs=BS)
print(sorted(os.listdir(OUT)))
'''
for rate, name in ((0.5, "p9_z4_r05"), (1.0, "p9_z4_r10")):
    out = [{"cell_type": "markdown", "metadata": {}, "source": f"# PLAN_v9 (Z4): stated-answer removal rate {rate}\nPre-registered in PLAN_v9.md. Kaggle: GPU, Internet on. Run all."},
           cells[1], cells[2], cells[3], wf("mmcot_mismatch.py"), cells[5], cells[6]] + \
          [wf(m) for m in ("mmcot_sprint.py", "rationale_interventions.py", "battery.py", "phase6.py", "phase9.py")] + [code(JOB.replace("__RATE__", repr(rate)))]
    nb = dict(src); nb["cells"] = out
    json.dump(nb, open(os.path.join(HERE, f"{name}.ipynb"), "w"), indent=1); print("wrote", name)
