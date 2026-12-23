"""Builds the PLAN_v6 / PLAN_v7 Kaggle notebooks from the setup cells of iap.ipynb and the current local modules."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
src = json.load(open(os.path.join(HERE, "iap.ipynb"))); cells = src["cells"]
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
wf = lambda n: code(f"%%writefile /kaggle/working/{n}\n" + open(os.path.join(HERE, n)).read())
assert "".join(cells[4]["source"]).startswith("%%writefile /kaggle/working/mmcot_mismatch.py")
assert "Load data" in "".join(cells[5]["source"]) and "Model loading" in "".join(cells[6]["source"])
HEAD = r'''import importlib, mmcot_sprint as SP, rationale_interventions as RI, battery as BT
for m_ in (M, SP, RI, BT): importlib.reload(m_)
C = dict(P=P, tr=tr, va=va, te=te, feats=feats, name_map=name_map, gen_val=gen_val, gen_test=gen_test,
         T5=T5ForMultimodalGeneration, Tok=AutoTokenizer)
'''
P6 = HEAD + r'''import phase6 as P6; importlib.reload(P6)
del model; gc.collect(); torch.cuda.empty_cache()
for kind, seed in __JOBS__:
    P6.run(kind, seed, C, OUT, do_profile=(kind == "rmc"), device=DEV, score_bs=BS)
print(sorted(os.listdir(OUT)))
'''
P7 = HEAD + r'''import phase7 as P7; importlib.reload(P7)
r1 = T5ForMultimodalGeneration.from_pretrained(RAT, patch_size=(145, 1024)).to(DEV).eval()
P7.run(C, OUT, r1, model, tok, device=DEV, bs=BS)
print(sorted(os.listdir(OUT)))
'''
jobs = {"p6_rmc_s0": [("rmc", 0)], "p6_rmc_s1": [("rmc", 1)], "p6_rmc_s2": [("rmc", 2)], "p6_iap_s12": [("iap", 1), ("iap", 2)]}
def build(name, body, mods, title):
    out = [{"cell_type": "markdown", "metadata": {}, "source": title}, cells[1], cells[2], cells[3], wf("mmcot_mismatch.py"),
           cells[5], cells[6]] + [wf(m) for m in mods] + [code(body)]
    nb = dict(src); nb["cells"] = out
    json.dump(nb, open(os.path.join(HERE, f"{name}.ipynb"), "w"), indent=1); print("wrote", name)
for name, j in jobs.items():
    build(name, P6.replace("__JOBS__", repr(j)), ["mmcot_sprint.py", "rationale_interventions.py", "battery.py", "phase6.py"],
          f"# PLAN_v6: {j}\nPre-registered in PLAN_v6.md. Kaggle: GPU, Internet on. Run all.")
build("p7_sc", P7, ["mmcot_sprint.py", "rationale_interventions.py", "battery.py", "phase7.py"],
      "# PLAN_v7: K = 10 self-consistency\nPre-registered in PLAN_v7.md. Kaggle: GPU, Internet on. Run all.")
