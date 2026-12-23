"""Builds p8_vlm.ipynb (PLAN_v8). Modern transformers environment (no MM-CoT pins)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
wf = lambda n: code(f"%%writefile /kaggle/working/{n}\n" + open(os.path.join(HERE, n)).read())
SETUP = r'''import sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.46.3", "accelerate==1.1.1", "datasets==3.1.0"], check=True)
import transformers, torch; print(sys.version, "| transformers", transformers.__version__, "| torch", torch.__version__, "| GPU", torch.cuda.get_device_name(0))
assert transformers.__version__ == "4.46.3", "restart the kernel and rerun this cell"
'''
DATA = r'''import os, json, subprocess
W = "/kaggle/working"; OUT = f"{W}/out"; os.makedirs(OUT, exist_ok=True); D = "/tmp/sqa"; os.makedirs(D, exist_ok=True)
for f in ["problems.json", "pid_splits.json"]:
    if not os.path.exists(f"{D}/{f}"):
        subprocess.run(f"wget -q -O {D}/{f} https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/{f}", shell=True, check=True)
'''
JOB = r'''import sys, time, numpy as np, torch
sys.path.insert(0, W)
import vlm_arm as V, rationale_interventions as RI
from datasets import load_dataset
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
P = json.load(open(f"{D}/problems.json")); te = json.load(open(f"{D}/pid_splits.json"))["test"]
ds = load_dataset("derek-thomas/ScienceQA", split="test")
assert all(ds[i]["question"].strip() == P[q]["question"].strip() for i, q in enumerate(te)), "HF order mismatch"
imgs = {q: ds[i]["image"] for i, q in enumerate(te)}
save = lambda n, o: json.dump(o, open(f"{OUT}/{n}.json", "w")); done = lambda n: os.path.exists(f"{OUT}/{n}.json")
load = lambda n: json.load(open(f"{OUT}/{n}.json"))
proc = AutoProcessor.from_pretrained(V.MODEL, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28)
model = Qwen2VLForConditionalGeneration.from_pretrained(V.MODEL, torch_dtype=torch.float16).to("cuda").eval()
BS = 8
if not done("vlm_rationales"):
    t = time.time(); save("vlm_rationales", V.generate(model, proc, P, te, imgs, bs=BS)); print(f"generation {time.time()-t:.0f}s", flush=True)
rats = load("vlm_rationales")
parse = float(np.mean([RI.split_vlm(P, q, rats[q]) is not None for q in te])); print("parse rate", parse, flush=True)
for q in te[:3]: print(" ", q, "|", rats[q][-200:].replace("\n", " "))
if parse < 0.70:
    raise SystemExit("PLAN_v8 stopping rule: parse rate < 0.70")
eng, bt, C = V.conditions(P, te, rats, imgs)
save("vlm_meta", {"F": eng["F"], "coverage": eng["coverage"], "parse_rate": parse, "target": eng["target"]})
save("bt_vlm_meta", {"F_b": bt["F_b"], "X": bt["X"], "N": bt["N"], "E": bt["E"], "coverage": eng["coverage"]})
if not done("vlm_orig_all"):
    save("vlm_orig_all", V.score(model, proc, P, te, {q: rats[q] for q in te}, imgs, bs=BS))
print("accuracy with own rationale (all):", np.mean([int(np.argmax(load("vlm_orig_all")[q])) == P[q]["answer"] for q in te]), flush=True)
for c, (PP, le, im) in C.items():
    n = f"ri_vlm_{c}"
    if done(n): continue
    t = time.time(); pr = V.score(model, proc, PP, list(le), le, im, bs=BS); save(n, pr)
    if c in ("ORIG", "E_ONLY", "E+T_TEXT_OTHER") or c.startswith("B_"): save(f"bt_vlm_{c}", pr)
    print(f"{c:18s} n={len(le)} {time.time()-t:.0f}s", flush=True)
orig = load("ri_vlm_ORIG"); tg = eng["target"]["ORIG"]
print("instrument: prefill follows own committed letter:", np.mean([int(np.argmax(orig[q])) == tg[q] for q in eng["F"]]))
print(sorted(os.listdir(OUT)))
'''
cells = [{"cell_type": "markdown", "metadata": {}, "source": "# PLAN_v8: cross-architecture arm (Qwen2-VL-2B-Instruct)\nPre-registered in PLAN_v8.md. Kaggle: GPU, Internet on. Run all."},
         code(SETUP), code(DATA)] + [wf(m) for m in ("mmcot_mismatch.py", "rationale_interventions.py", "battery.py", "vlm_arm.py")] + [code(JOB)]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(os.path.join(HERE, "p8_vlm.ipynb"), "w"), indent=1); print("wrote p8_vlm.ipynb")
