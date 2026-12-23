"""Builds the PLAN_v17 stage-1 / IAP / smoke notebooks: p17_smoke, p17s1_full, p17s1_f{0,1}, p17_iap_s{0,1}.
Same environment cells as every MM-CoT-reader notebook (iap.ipynb cells 1-2); the ScienceQA download and load cells
are replaced by an M3CoT setup (phase17.setup). Session-safe: outputs of a previous session attached as input are
restored into OUT first (stage 1 keeps its weights and generation chunks; phase10 resumes from its checkpoint)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = json.load(open(os.path.join(HERE, "iap.ipynb"))); cells = src["cells"]
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
wf = lambda n: code(f"%%writefile /kaggle/working/{n}\n" + open(os.path.join(HERE, n)).read())
assert "Setup 1/3" in "".join(cells[1]["source"]) and "Setup 2/3" in "".join(cells[2]["source"])
MODS = ["mmcot_mismatch.py", "mmcot_sprint.py", "rationale_interventions.py", "battery.py", "phase6.py", "phase10.py",
        "phase12.py", "phase13.py", "phase17.py"]
SETUP3 = r'''# ---- Setup 3/3 (M3CoT): official code only; data and vision features come from phase17.setup ----
import subprocess, shutil, glob
def sh(c): print("$", c); subprocess.run(c, shell=True, check=True)
if not os.path.exists(REPO): sh(f"git clone -q https://github.com/amazon-science/mm-cot.git {REPO}")
for f in [*glob.glob("/kaggle/input/**/p17*", recursive=True), *glob.glob("/kaggle/input/**/p13s1_f*", recursive=True)]:   # resume
    d = os.path.join(OUT, os.path.basename(f))
    if os.path.isfile(f) and not os.path.exists(d): shutil.copy(f, d); print("restored", os.path.basename(f))
'''
LOAD = r'''# ---- Load M3CoT + ViT features ----
import time, importlib
sys.path.insert(0, REPO); sys.path.insert(0, WORK)
import mmcot_mismatch as M, phase17 as F
from model import T5ForMultimodalGeneration
from transformers import AutoTokenizer
t0 = time.time(); P, S, feats, name_map = F.setup(BIG, DEV)
print("train/val/test", len(S["train"]), len(S["val"]), len(S["test"]), "| features", tuple(feats.shape), feats.dtype,
      "| setup", round(time.time() - t0), "s", flush=True)
'''
JOBS = {
    "p17_smoke": r'''import json, numpy as np
info = {"n": {k: len(v) for k, v in S.items()}, "feats": list(feats.shape), "gpu": torch.cuda.get_device_name(0)}
tr, va, te = S["train"], S["val"], S["test"]
C1 = F.ctx(P, {"train": tr[:400], "val": va[:48], "test": te[:48]}, feats, name_map, T5ForMultimodalGeneration, AutoTokenizer)
t = time.time(); gen = F.s1_full(C1, OUT, epochs=1); info["s1_seconds_total"] = time.time() - t
info["s1_train_log"] = json.load(open(f"{OUT}/p17s1_full_train_log.json"))
st = {q: F.stated(P, q, gen[q]) for q in gen}
info["gen_n"] = len(gen); info["gen_parse_rate"] = 100 * np.mean([s is not None for s in st.values()])
info["gen_stated_right"] = 100 * np.mean([s[2] == P[q]["answer"] for q, s in st.items() if s]) if any(st.values()) else None
info["gen_examples"] = {q: gen[q][:600] for q in list(gen)[:4]}
C2 = F.ctx(P, {"train": tr[:200], "val": va[:48], "test": te[:48]}, feats, name_map, T5ForMultimodalGeneration, AutoTokenizer,
           gen_val={q: gen[q] for q in va[:48]}, gen_test={q: gen[q] for q in te[:48]})
rats, _ = F.arm_rationales("keep", P, tr[:200], {})
t = time.time(); F.s2("keep", 0, C2, OUT, rats, epochs=2); info["s2_seconds_200q_2ep"] = time.time() - t
for f in os.listdir(OUT):
    if f.startswith("p17s1_full_weights"): os.remove(os.path.join(OUT, f))
json.dump(info, open(f"{OUT}/p17_smoke_info.json", "w"), indent=1); print(json.dumps(info, indent=1)[:3000])
print(sorted(os.listdir(OUT)))
''',
    "p17s1_full": r'''C = F.ctx(P, S, feats, name_map, T5ForMultimodalGeneration, AutoTokenizer)
gen = F.s1_full(C, OUT, epochs=20)
print("generated", len(gen), "of", len(S["val"]) + len(S["test"])); print(sorted(os.listdir(OUT)))
''',
}
for k in (0, 1):
    JOBS[f"p17s1_f{k}"] = r'''C = F.ctx(P, S, feats, name_map, T5ForMultimodalGeneration, AutoTokenizer)
for f in glob.glob(f"{OUT}/p17s1_f__K___*"): os.rename(f, f.replace("p17s1_f__K___", "p13s1_f__K___"))   # resume under phase13 names
print(F.s1_fold(__K__, C, OUT, 20))
'''.replace("__K__", str(k))
for s in (0, 1):
    JOBS[f"p17_iap_s{s}"] = r'''import phase10 as P10
C = F.ctx(P, S, feats, name_map, T5ForMultimodalGeneration, AutoTokenizer)
for f in glob.glob(f"{OUT}/p17iap_s__S___*"): os.rename(f, f.replace("p17iap_s__S___", "iap20_base_s__S___"))   # resume
status = P10.run("base", __S__, C, OUT, device=DEV, score_bs=32)
if status == "done":
    for f in glob.glob(f"{OUT}/iap20_base_s__S___*"): os.rename(f, f.replace("iap20_base_s__S___", "p17iap_s__S___"))
print("STATUS", status); print(sorted(os.listdir(OUT)))
'''.replace("__S__", str(s))
for name, job in JOBS.items():
    out = [md(f"# PLAN_v17 (M3CoT replication): {name}\nKaggle: GPU, Internet on. Run all."), cells[1], cells[2], code(SETUP3)] + \
          [wf(m) for m in MODS] + [code(LOAD), code(job)]
    nb = dict(src); nb["cells"] = out
    json.dump(nb, open(os.path.join(HERE, f"{name}.ipynb"), "w"), indent=1); print("wrote", name)
