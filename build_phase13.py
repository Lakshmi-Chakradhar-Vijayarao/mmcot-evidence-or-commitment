"""Builds the PLAN_v13 Part B Kaggle notebooks (MM-CoT reader setup cells of iap.ipynb; transformers 4.30).
  python3 build_phase13.py smoke                 p13s1_smoke.ipynb (engineering timing run, not analysable)
  python3 build_phase13.py s1 --epochs E         p13s1_f{0,1}.ipynb (E fixed by the PLAN_v13 rule from the smoke run)
  python3 build_phase13.py s2                    p13mm_crossfit_s{0,1}.ipynb (inputs: the two s1 kernels' outputs)"""
import argparse, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = json.load(open(os.path.join(HERE, "iap.ipynb"))); cells = src["cells"]
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
wf = lambda n: code(f"%%writefile /kaggle/working/{n}\n" + open(os.path.join(HERE, n)).read())
assert "".join(cells[4]["source"]).startswith("%%writefile /kaggle/working/mmcot_mismatch.py")
MODS = ["mmcot_sprint.py", "rationale_interventions.py", "battery.py", "phase6.py", "phase12.py", "phase13.py"]
HEAD = r'''import importlib, glob, time, mmcot_sprint as SP, rationale_interventions as RI, battery as BT, phase6 as P6, phase12 as P12, phase13 as P13
for m_ in (M, SP, RI, BT, P6, P12, P13): importlib.reload(m_)
C = dict(P=P, tr=tr, va=va, te=te, feats=feats, name_map=name_map, gen_val=gen_val, gen_test=gen_test,
         T5=T5ForMultimodalGeneration, Tok=AutoTokenizer)
del model; gc.collect(); torch.cuda.empty_cache()
'''
JOB = {
    "smoke": HEAD + r'''t0 = time.time()
g = P13.s1(0, C, OUT, epochs=1, max_train=400, max_gen=128, device=DEV)
L = json.load(open(f"{OUT}/p13s1_f0_train_log.json"))
step_s = L["seconds"] / (400 / 8); total = time.time() - t0
print(json.dumps({"seconds_per_step": step_s, "train_seconds": L["seconds"], "total_seconds": total,
                  "gen_seconds_per_item_upper": (total - L["seconds"]) / 128, "example": g[next(iter(g))][:300]}, indent=1))
print(torch.cuda.max_memory_allocated() / 2**30, "GiB peak")
''',
    "s1": HEAD + r'''P13.s1(__FOLD__, C, OUT, epochs=__EPOCHS__, device=DEV)
print(sorted(os.listdir(OUT)))
''',
    "s2": HEAD + r'''oof = {}
for k in (0, 1):
    h = glob.glob(f"/kaggle/input/**/p13s1_f{k}_rationales.json", recursive=True); assert len(h) == 1, (k, h)
    oof.update(json.load(open(h[0])))
assert set(oof) == set(tr), (len(oof), len(tr))
P13.s2(__SEED__, C, OUT, oof, device=DEV, score_bs=BS)
print(sorted(os.listdir(OUT)))
''',
}


def write(name, title, job):
    out = [md(f"# {title}\nPLAN_v13 Part B. Kaggle: GPU, Internet on. Run all."), cells[1], cells[2], cells[3],
           wf("mmcot_mismatch.py"), cells[5], cells[6]] + [wf(m) for m in MODS] + [code(job)]
    nb = dict(src); nb["cells"] = out
    json.dump(nb, open(os.path.join(HERE, f"{name}.ipynb"), "w"), indent=1); print("wrote", name)


ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["smoke", "s1", "s2"]); ap.add_argument("--epochs", type=int)
a = ap.parse_args()
if a.what == "smoke":
    write("p13s1_smoke", "Stage-1 engineering smoke (timing only, not analysable)", JOB["smoke"])
elif a.what == "s1":
    assert a.epochs, "--epochs required (PLAN_v13 rule)"
    for k in (0, 1):
        write(f"p13s1_f{k}", f"Stage-1 fold {k}: train on half {1 - k}, generate for half {k} ({a.epochs} epochs)",
              JOB["s1"].replace("__FOLD__", str(k)).replace("__EPOCHS__", str(a.epochs)))
else:
    for s in (0, 1):
        write(f"p13mm_crossfit_s{s}", f"Stage-2 cross-fitted reader, seed {s}", JOB["s2"].replace("__SEED__", str(s)))
