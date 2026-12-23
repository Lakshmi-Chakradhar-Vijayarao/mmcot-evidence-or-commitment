"""Builds the PLAN_v10 Kaggle notebooks (p10_base_s{0,1,2}.ipynb, p10_large_s0.ipynb) from the setup cells of iap.ipynb.
Each notebook is session-safe: if it pauses at the time budget, push the same notebook again as a new kernel with the
previous kernel's output attached as input; it resumes from the checkpoint and finishes when it reports COMPLETE."""
import json, os, sys
ONLY = sys.argv[1:]   # amendment 1: rebuild only the named notebooks (base notebooks stay as frozen)
HERE = os.path.dirname(os.path.abspath(__file__))
src = json.load(open(os.path.join(HERE, "iap.ipynb"))); cells = src["cells"]
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
wf = lambda n: code(f"%%writefile /kaggle/working/{n}\n" + open(os.path.join(HERE, n)).read())
assert "".join(cells[4]["source"]).startswith("%%writefile /kaggle/working/mmcot_mismatch.py")
assert "Load data" in "".join(cells[5]["source"]) and "Model loading" in "".join(cells[6]["source"])
JOB = r'''import importlib, mmcot_sprint as SP, phase10 as P10
for m_ in (M, SP, P10): importlib.reload(m_)
C = dict(P=P, tr=tr, va=va, te=te, feats=feats, name_map=name_map, T5=T5ForMultimodalGeneration, Tok=AutoTokenizer)
del model; gc.collect(); torch.cuda.empty_cache()
status = P10.run(__SIZE__, __SEED__, C, OUT, device=DEV, score_bs=__SBS__)
print("STATUS", status); print(sorted(os.listdir(OUT)))
'''
for size, seed, sbs in (("base", 0, 32), ("base", 1, 32), ("base", 2, 32), ("large", 0, 16)):
    name = f"p10_{size}_s{seed}"
    if ONLY and name not in ONLY: continue
    out = [{"cell_type": "markdown", "metadata": {}, "source": f"# PLAN_v10: direct-answer model, 20 epochs, {size}, seed {seed}\n"
            "Pre-registered in PLAN_v10.md. Kaggle: GPU, Internet on. Run all. If it prints STATUS paused, push it again "
            "with this kernel's output attached; it resumes."},
           code("import os\nos.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'   # amendment 1: allocator only") if size == "large" else None,
           cells[1], cells[2], cells[3], wf("mmcot_mismatch.py"), cells[5], cells[6]] + \
          [wf(m) for m in ("mmcot_sprint.py", "phase10.py")] + \
          [code(JOB.replace("__SIZE__", repr(size)).replace("__SEED__", repr(seed)).replace("__SBS__", repr(sbs)))]
    out = [c for c in out if c is not None]
    nb = dict(src); nb["cells"] = out
    json.dump(nb, open(os.path.join(HERE, f"{name}.ipynb"), "w"), indent=1); print("wrote", name)
