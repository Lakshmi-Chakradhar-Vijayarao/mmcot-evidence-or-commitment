"""Builds the PLAN_v12 Kaggle notebooks.
  p12mm_{keep,remove,corrupt}_s{0,1}.ipynb   MM-CoT reader (setup cells of iap.ipynb; transformers 4.30)
  p12dec_{keep,remove,corrupt}_s{0,1,2}.ipynb decoder reader (Kaggle's own modern transformers; no image features)"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = json.load(open(os.path.join(HERE, "iap.ipynb"))); cells = src["cells"]
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
wf = lambda n: code(f"%%writefile /kaggle/working/{n}\n" + open(os.path.join(HERE, n)).read())
assert "".join(cells[4]["source"]).startswith("%%writefile /kaggle/working/mmcot_mismatch.py")
MODS = ["mmcot_sprint.py", "rationale_interventions.py", "battery.py", "phase6.py", "phase12.py"]

MM_JOB = r'''import importlib, mmcot_sprint as SP, rationale_interventions as RI, battery as BT, phase6 as P6, phase12 as P12, phase12_mm as PM
for m_ in (M, SP, RI, BT, P6, P12, PM): importlib.reload(m_)
C = dict(P=P, tr=tr, va=va, te=te, feats=feats, name_map=name_map, gen_val=gen_val, gen_test=gen_test,
         T5=T5ForMultimodalGeneration, Tok=AutoTokenizer)
del model; gc.collect(); torch.cuda.empty_cache()
PM.run(__ARM__, __SEED__, C, OUT, device=DEV, score_bs=BS)
print(sorted(os.listdir(OUT)))
'''
for arm in ("keep", "remove", "corrupt"):
    for seed in (0, 1):
        name = f"p12mm_{arm}_s{seed}"
        out = [md(f"# PLAN_v12: MM-CoT reader, arm {arm}, seed {seed}\nPre-registered in PLAN_v12.md. Kaggle: GPU, Internet on. Run all."),
               cells[1], cells[2], cells[3], wf("mmcot_mismatch.py"), cells[5], cells[6]] + [wf(m) for m in MODS + ["phase12_mm.py"]] + \
              [code(MM_JOB.replace("__ARM__", repr(arm)).replace("__SEED__", repr(seed)))]
        nb = dict(src); nb["cells"] = out
        json.dump(nb, open(os.path.join(HERE, f"{name}.ipynb"), "w"), indent=1); print("wrote", name)

DEC_SETUP = r'''# ---- Setup: data, official prompt builder, released base rationales (no image features, no transformers pin) ----
import os, sys, json, subprocess, gc, torch, transformers
print("transformers", transformers.__version__, "| torch", torch.__version__, "| GPU", torch.cuda.get_device_name(0))
def sh(c): print("$", c); subprocess.run(c, shell=True, check=True)
WORK = "/kaggle/working"; BIG = "/tmp/mmcot_big"; REPO = f"{BIG}/mm-cot"; OUT = f"{WORK}/out"
for d in (BIG, OUT): os.makedirs(d, exist_ok=True)
if not os.path.exists(REPO): sh(f"git clone -q https://github.com/amazon-science/mm-cot.git {REPO}")
SQA = f"{BIG}/scienceqa"; os.makedirs(SQA, exist_ok=True)
for f in ["problems.json", "pid_splits.json"]:
    if not os.path.exists(f"{SQA}/{f}"): sh(f"wget -q -O {SQA}/{f} https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/{f}")
RAT = f"{BIG}/mm-cot-base-rationale"
if not os.path.exists(f"{RAT}/predictions_ans_test.json"):
    sh(f"wget -q -c -O {BIG}/r.zip https://huggingface.co/cooelf/mm-cot/resolve/main/mm-cot-base-rationale.zip")
    sh(f"cd {BIG} && unzip -q -o r.zip 'mm-cot-base-rationale/predictions_ans_*.json' -x '__MACOSX/*' '*/._*' && rm r.zip")
sys.path.insert(0, REPO); sys.path.insert(0, WORK)
'''
DEC_JOB = r'''import importlib, mmcot_mismatch as M, phase12 as P12, phase12_dec as PD
for m_ in (M, P12, PD): importlib.reload(m_)
from transformers import AutoModelForCausalLM, AutoTokenizer
P = json.load(open(f"{SQA}/problems.json")); S = json.load(open(f"{SQA}/pid_splits.json"))
M.add_captions(P, json.load(open(f"{REPO}/data/instruct_captions.json"))["captions"])
tr, va, te = S["train"], S["val"], S["test"]
gen_test = dict(zip(te, json.load(open(f"{RAT}/predictions_ans_test.json"))["preds"]))
gen_val = dict(zip(va, json.load(open(f"{RAT}/predictions_ans_eval.json"))["preds"]))
D = dict(P=P, tr=tr, va=va, te=te, gen_val=gen_val, gen_test=gen_test, AutoModelForCausalLM=AutoModelForCausalLM, AutoTokenizer=AutoTokenizer)
PD.run(__ARM__, __SEED__, D, OUT)
print(sorted(os.listdir(OUT)))
'''
for arm in ("keep", "remove", "corrupt"):
    for seed in (0, 1, 2):
        name = f"p12dec_{arm}_s{seed}"
        out = [md(f"# PLAN_v12: decoder reader (Qwen2.5-0.5B), arm {arm}, seed {seed}\nPre-registered in PLAN_v12.md. Kaggle: GPU, Internet on. Run all."),
               code(DEC_SETUP), wf("mmcot_mismatch.py")] + [wf(m) for m in MODS + ["phase12_dec.py"]] + \
              [code(DEC_JOB.replace("__ARM__", repr(arm)).replace("__SEED__", repr(seed)))]
        nb = dict(src); nb["cells"] = out
        json.dump(nb, open(os.path.join(HERE, f"{name}.ipynb"), "w"), indent=1); print("wrote", name)
