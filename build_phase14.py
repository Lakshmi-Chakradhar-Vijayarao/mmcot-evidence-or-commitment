"""Builds the PLAN_v14 Kaggle notebooks p14_m3cot.ipynb and p14_mathvista.ipynb (modern transformers, as PLAN_v8)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
wf = lambda n: code(f"%%writefile /kaggle/working/{n}\n" + open(os.path.join(HERE, n)).read())
SETUP = r'''import sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.46.3", "accelerate==1.1.1"], check=True)
import transformers, torch; print(sys.version, "| transformers", transformers.__version__, "| torch", torch.__version__, "| GPU", torch.cuda.get_device_name(0))
assert transformers.__version__ == "4.46.3", "restart the kernel and rerun this cell"
'''
URLS = {"m3cot": ["LightChen2333/M3CoT/parquet/default/test/0", "LightChen2333/M3CoT/parquet/default/test/1"],
        "mathvista": ["AI4Math/MathVista/parquet/default/testmini/0"]}
JOB = r'''import os, sys, json, subprocess, glob, numpy as np, torch, pyarrow.parquet as pq
W = "/kaggle/working"; OUT = f"{W}/out"; D = "/tmp/bench"; os.makedirs(OUT, exist_ok=True); os.makedirs(D, exist_ok=True)
sys.path.insert(0, W)
import phase14 as P14, vlm_arm as V
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
BENCH = __BENCH__
for i, u in enumerate(__URLS__):
    f = f"{D}/{BENCH}_{i}.parquet"
    if not os.path.exists(f): subprocess.run(["wget", "-q", "-O", f, f"https://huggingface.co/api/datasets/{u}.parquet"], check=True)
rows = [r for f in sorted(glob.glob(f"{D}/{BENCH}_*.parquet")) for r in pq.read_table(f).to_pylist()]
P, I = (P14.load_m3cot if BENCH == "m3cot" else P14.load_mathvista)(rows)
imgs = {q: P14._img(I[q]) for q in P}; print(BENCH, len(P), "questions", flush=True)
P14.restore(OUT)
proc = AutoProcessor.from_pretrained(V.MODEL, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28)
model = Qwen2VLForConditionalGeneration.from_pretrained(V.MODEL, torch_dtype=torch.float16).to("cuda").eval()
finished = P14.run(BENCH, P, imgs, model, proc, OUT, bs=8)
print("FINISHED" if finished else "PAUSED (re-push with this kernel's output attached)", sorted(os.listdir(OUT)))
'''
for b in ("m3cot", "mathvista"):
    cells = [{"cell_type": "markdown", "metadata": {}, "source": f"# PLAN_v14: Qwen2-VL-2B-Instruct on {b}\nPre-registered in PLAN_v14.md. Kaggle: GPU, Internet on. Run all."},
             code(SETUP)] + [wf(m) for m in ("mmcot_mismatch.py", "rationale_interventions.py", "battery.py", "vlm_arm.py", "phase14.py")] + \
            [code(JOB.replace("__BENCH__", repr(b)).replace("__URLS__", repr(URLS[b])))]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(os.path.join(HERE, f"p14_{b}.ipynb"), "w"), indent=1); print("wrote", f"p14_{b}.ipynb")
