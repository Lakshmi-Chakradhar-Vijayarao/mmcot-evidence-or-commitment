"""Builds the PLAN_v15 Part D notebooks p15_{Rfix,Rdrop}_s{0,1}.ipynb. Same cells as build_phase15.py (Part B); only the
job cell differs: it loads the arm's edited rationales (p15d_<arm>_rationales.json, full training set) and p15d_arms.json
instead of the two fold files and p15_arms.json. Input dataset: <acct>/mmcot-p15d-inputs."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = json.load(open(os.path.join(HERE, "iap.ipynb"))); cells = src["cells"]
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
wf = lambda n: code(f"%%writefile /kaggle/working/{n}\n" + open(os.path.join(HERE, n)).read())
assert "".join(cells[4]["source"]).startswith("%%writefile /kaggle/working/mmcot_mismatch.py")
MODS = ["mmcot_sprint.py", "rationale_interventions.py", "battery.py", "phase6.py", "phase12.py", "phase13.py", "phase15.py"]
JOB = r'''import importlib, glob, time, mmcot_sprint as SP, rationale_interventions as RI, battery as BT, phase6 as P6, phase12 as P12, phase13 as P13, phase15 as P15
for m_ in (M, SP, RI, BT, P6, P12, P13, P15): importlib.reload(m_)
C = dict(P=P, tr=tr, va=va, te=te, feats=feats, name_map=name_map, gen_val=gen_val, gen_test=gen_test,
         T5=T5ForMultimodalGeneration, Tok=AutoTokenizer)
del model; gc.collect(); torch.cuda.empty_cache()
h = glob.glob("/kaggle/input/**/p15d___ARM___rationales.json", recursive=True); assert len(h) == 1, h
oof = json.load(open(h[0]))
assert set(oof) == set(tr), (len(oof), len(tr))
h = glob.glob("/kaggle/input/**/p15d_arms.json", recursive=True); assert len(h) == 1, h
arms = json.load(open(h[0]))
print(P15.run("__ARM__", __SEED__, C, OUT, oof, arms, device=DEV, score_bs=BS))
'''
for arm in ("Rfix", "Rdrop"):
    for s in (0, 1):
        name = f"p15_{arm}_s{s}"
        out = [md(f"# PLAN_v15 Part D: reader trained on arm {arm}, seed {s}\nKaggle: GPU, Internet on. Run all."),
               cells[1], cells[2], cells[3], wf("mmcot_mismatch.py"), cells[5], cells[6]] + [wf(m) for m in MODS] + \
              [code(JOB.replace("__ARM__", arm).replace("__SEED__", str(s)))]
        nb = dict(src); nb["cells"] = out
        json.dump(nb, open(os.path.join(HERE, f"{name}.ipynb"), "w"), indent=1); print("wrote", name)
