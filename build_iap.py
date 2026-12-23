"""Builds iap.ipynb (PLAN_v4, Phase 7: independent answer path) from the setup cells of ri_base.ipynb
and the current local mmcot_mismatch.py / mmcot_sprint.py."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
src = json.load(open(os.path.join(HERE, "ri_base.ipynb")))
cells = src["cells"]


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


def writefile(name):
    return code(f"%%writefile /kaggle/working/{name}\n" + open(os.path.join(HERE, name)).read())


JOB = r'''import importlib, time, mmcot_sprint as SP; importlib.reload(M); importlib.reload(SP)
def save(n, o): json.dump(o, open(f"{OUT}/{n}.json", "w"))
def done(n): return os.path.exists(f"{OUT}/{n}.json")
def load(n): return json.load(open(f"{OUT}/{n}.json"))
wrap = lambda r: ("Solution: " + M.strip_solution_prefix(r)).strip()          # the format the answer stage reads
EMPTY = lambda qids: {q: "" for q in qids}                                      # no rationale: QCM -> A
def probs(m, tk, qids, le): return SP.option_probs(m, tk, P, qids, le, M.image_getter(qids, feats, name_map, "real"), bs=BS)
def acc(pr, qids): return 100 * np.mean([int(np.argmax(pr[q])) == P[q]["answer"] for q in qids])

# ---- 1) MM-CoT base reference: released answer model reading the released rationales ----
for split, qids, gen in (("test", te, gen_test), ("val", va, gen_val)):
    n = f"mm_base_{split}"
    if not done(n):
        t = time.time(); save(n, probs(model, tok, qids, {q: wrap(gen[q]) for q in qids})); print(n, f"{time.time()-t:.0f}s", flush=True)
    print(n, "acc", round(acc(load(n), qids), 2))
mmt = load("mm_base_test")
print("instrument (base): argmax == released answer:", np.mean([M.OPTIONS[int(np.argmax(mmt[q]))] == M.extract(released_ans[q]) for q in te]))
del model; gc.collect(); torch.cuda.empty_cache()

# ---- 2) Train the independent answer path (never sees a rationale) ----
if not done("iap_test"):
    INIT = "declare-lab/flan-alpaca-base"
    tok_i = AutoTokenizer.from_pretrained(INIT)
    iap = T5ForMultimodalGeneration.from_pretrained(INIT, patch_size=(145, 1024)).to(DEV)
    pairs = [M.build_input(P, q, "") for q in tr]
    texts, tgts = [a for a, b in pairs], [b for a, b in pairs]
    print("example input:", texts[0][:240], "| target:", tgts[0])
    hist, best = [], {"acc": -1.0}
    def on_epoch(ep, m):
        if ep % 2: return
        t = time.time(); pv = probs(m, tok_i, va, EMPTY(va)); a = acc(pv, va)
        hist.append({"epoch": ep, "val_acc": a}); print(f"epoch {ep}: val acc {a:.2f} ({time.time()-t:.0f}s)", flush=True)
        if a > best["acc"]:
            best.update(acc=a, epoch=ep, val=pv, state={k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
    t = time.time()
    log = M.finetune(iap, tok_i, texts, tgts, M.image_getter(tr, feats, name_map, "real"),
                     epochs=10, bs=8, accum=1, lr=5e-5, seed=0, on_epoch_end=on_epoch)
    print(f"training {time.time()-t:.0f}s; best epoch {best['epoch']} val acc {best['acc']:.2f}", flush=True)
    iap.load_state_dict(best.pop("state")); iap.eval()
    save("iap_val", best.pop("val")); save("iap_train_log", {"loss": log, "val_hist": hist, "best": best})
    save("iap_test", probs(iap, tok_i, te, EMPTY(te)))
    del iap; gc.collect(); torch.cuda.empty_cache()
print("IAP test acc", round(acc(load("iap_test"), te), 2), "| val", round(acc(load("iap_val"), va), 2))

# ---- 3) Secondary: MM-CoT large reference ----
RATd, ANSd = f"{BIG}/mm-cot-large-rationale", f"{BIG}/mm-cot-large-answer"
for z, d in [("mm-cot-large-rationale.zip", RATd), ("mm-cot-large-answer.zip", ANSd)]:
    if not os.path.exists(f"{d}/pytorch_model.bin"):
        sh(f"wget -q -c -O {BIG}/{z} {HF}/mm-cot/resolve/main/{z}"); sh(f"cd {BIG} && unzip -q -o {z} -x '__MACOSX/*' '*/._*' && rm {z}")
tokL = AutoTokenizer.from_pretrained(ANSd)
mL = T5ForMultimodalGeneration.from_pretrained(ANSd, patch_size=(145, 1024)).to(DEV).eval()
genL = {"test": (te, f"{RATd}/predictions_ans_test.json"), "val": (va, f"{RATd}/predictions_ans_eval.json")}
for split, (qids, f) in genL.items():
    n = f"mm_large_{split}"
    if not os.path.exists(f): print("missing", f); continue
    if not done(n):
        g = dict(zip(qids, json.load(open(f))["preds"]))
        t = time.time(); save(n, probs(mL, tokL, qids, {q: wrap(g[q]) for q in qids})); print(n, f"{time.time()-t:.0f}s", flush=True)
    print(n, "acc", round(acc(load(n), qids), 2))
relL = dict(zip(te, json.load(open(f"{ANSd}/predictions_ans_test.json"))["preds"]))
mlt = load("mm_large_test")
print("instrument (large): argmax == released answer:", np.mean([M.OPTIONS[int(np.argmax(mlt[q]))] == M.extract(relL[q]) for q in te]))
print(sorted(os.listdir(OUT)))
'''

def is_writefile(c, name):
    return "".join(c["source"]).startswith(f"%%writefile /kaggle/working/{name}")

out = [
    {"cell_type": "markdown", "metadata": {},
     "source": "# PLAN_v4 (Phase 7): independent answer path\nPre-registered in PLAN_v4.md (2026-11-15). Kaggle: GPU, Internet on. Run all. About 2–3 hours on a T4."},
    cells[1], cells[2], cells[3],
    writefile("mmcot_mismatch.py"),
    cells[5], cells[7],
    writefile("mmcot_sprint.py"),
    code(JOB),
]
assert is_writefile(cells[4], "mmcot_mismatch.py") and is_writefile(cells[8], "mmcot_sprint.py")
assert "Load data" in "".join(cells[5]["source"]) and "Model loading" in "".join(cells[7]["source"])
nb = dict(src); nb["cells"] = out
json.dump(nb, open(os.path.join(HERE, "iap.ipynb"), "w"), indent=1)
print("wrote iap.ipynb with", len(out), "cells")
