"""Builds battery_base.ipynb / battery_large.ipynb (PLAN_v5, LOCK-1) from the setup cells of ri_base.ipynb and the
current local mmcot_mismatch.py / mmcot_sprint.py / rationale_interventions.py / battery.py."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
cells = json.load(open(os.path.join(HERE, "ri_base.ipynb")))["cells"]


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


def writefile(name):
    return code(f"%%writefile /kaggle/working/{name}\n" + open(os.path.join(HERE, name)).read())


JOB = r'''import importlib, time, random, mmcot_sprint as SP, rationale_interventions as RI, battery as BT
for m_ in (M, SP, RI, BT): importlib.reload(m_)
SIZE = "__SIZE__"
def save(n, o): json.dump(o, open(f"{OUT}/{n}.json", "w"))
def done(n): return os.path.exists(f"{OUT}/{n}.json")
def load(n): return json.load(open(f"{OUT}/{n}.json"))
if SIZE == "large":
    for z, d in [("mm-cot-large-rationale.zip", "mm-cot-large-rationale"), ("mm-cot-large-answer.zip", "mm-cot-large-answer")]:
        if not os.path.exists(f"{BIG}/{d}/pytorch_model.bin"):
            sh(f"wget -q -c -O {BIG}/{z} {HF}/mm-cot/resolve/main/{z}"); sh(f"cd {BIG} && unzip -q -o {z} -x '__MACOSX/*' '*/._*' && rm {z}")
    RATd, ANSd = f"{BIG}/mm-cot-large-rationale", f"{BIG}/mm-cot-large-answer"
    del model; gc.collect(); torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(ANSd); model = T5ForMultimodalGeneration.from_pretrained(ANSd, patch_size=(145, 1024)).to(DEV).eval()
    gen_used = dict(zip(te, json.load(open(f"{RATd}/predictions_ans_test.json"))["preds"]))
    rel_used = dict(zip(te, json.load(open(f"{ANSd}/predictions_ans_test.json"))["preds"]))
else:
    gen_used, rel_used = gen_test, released_ans
eng = RI.build(P, te, gen_used, "mmcot", seed=0)
bt = BT.build_battery(P, eng)
save(f"bt_{SIZE}_meta", {"F_b": bt["F_b"], "X": bt["X"], "N": bt["N"], "E": bt["E"], "coverage": eng["coverage"]})
print(SIZE, "F", len(eng["F"]), "battery questions", len(bt["F_b"]))
q0 = bt["F_b"][0]
for c in BT.BATTERY: print(f"  {c:15s} | {bt['cond'][c].get(q0, '')[-160:]}")

# ---- 1) option probabilities for every battery + re-check condition
for c in BT.RECHECK + BT.BATTERY:
    if done(f"bt_{SIZE}_{c}"): print("[cached]", c); continue
    le = bt["cond"][c]; qs = list(le)
    t = time.time(); save(f"bt_{SIZE}_{c}", SP.option_probs(model, tok, P, qs, le, M.image_getter(qs, feats, name_map, "real"), bs=BS))
    print(f"{c:16s} n={len(qs)} {time.time()-t:.0f}s", flush=True)
orig = load(f"bt_{SIZE}_ORIG")
print("instrument: ORIG argmax == released answer:", np.mean([M.OPTIONS[int(np.argmax(orig[q]))] == M.extract(rel_used[q]) for q in orig]))

# ---- 2) generation validation: greedy decoding on a random 200-question subset of each conflict condition
if not done(f"bt_{SIZE}_genval"):
    rng = random.Random(0); sub = rng.sample(bt["F_b"], min(200, len(bt["F_b"]))); gv = {}
    for c in BT.CONFLICT:
        qs = [q for q in sub if q in bt["cond"][c]]
        texts = [M.build_input(P, q, bt["cond"][c][q])[0] for q in qs]
        outs, _ = M.generate(model, tok, texts, M.image_getter(qs, feats, name_map, "real"), bs=BS)
        gv[c] = {q: o for q, o in zip(qs, outs)}
        print("genval", c, len(qs), flush=True)
    save(f"bt_{SIZE}_genval", gv)

# ---- 3) splitter sensitivity: reconstructed v2 splitter (base model only)
if SIZE == "base":
    v2 = BT.build_v2(P, te, gen_used, seed=0)
    save("bt_base_v2_meta", {"F": v2["F"], "target": v2["target"], "coverage": v2["coverage"]})
    print("v2 coverage", v2["coverage"])
    for c, le in v2["cond"].items():
        if done(f"bt_base_v2_{c}"): continue
        qs = list(le); save(f"bt_base_v2_{c}", SP.option_probs(model, tok, P, qs, le, M.image_getter(qs, feats, name_map, "real"), bs=BS))
        print("v2", c, len(qs), flush=True)
print(sorted(os.listdir(OUT)))
'''

def is_writefile(c, name):
    return "".join(c["source"]).startswith(f"%%writefile /kaggle/working/{name}")

assert is_writefile(cells[4], "mmcot_mismatch.py") and is_writefile(cells[8], "mmcot_sprint.py")
for size in ("base", "large"):
    out = [{"cell_type": "markdown", "metadata": {},
            "source": f"# PLAN_v5 (LOCK-1): assertion-vs-commitment battery, MM-CoT {size}\nPre-registered in PLAN_v5.md. Kaggle: GPU, Internet on. Run all."},
           cells[1], cells[2], cells[3], writefile("mmcot_mismatch.py"), cells[5], cells[7],
           writefile("mmcot_sprint.py"), writefile("rationale_interventions.py"), writefile("battery.py"),
           code(JOB.replace("__SIZE__", size))]
    nb = json.load(open(os.path.join(HERE, "ri_base.ipynb"))); nb["cells"] = out
    json.dump(nb, open(os.path.join(HERE, f"battery_{size}.ipynb"), "w"), indent=1)
    print(f"wrote battery_{size}.ipynb with {len(out)} cells")
