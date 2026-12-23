"""CPU test for phase14 (PLAN_v14) with vlm_arm.generate/score stubbed (no model). Uses real benchmark rows.
Checks: run() writes every condition file; a zero time budget stops before scoring and a second call resumes without
regenerating; G conditions exist only for m3cot; the parse-rate stopping rule writes meta but no conditions.
Run: python tests/test_phase14.py <dir with the M3CoT test + MathVista testmini parquet files>"""
import glob, json, os, sys, tempfile
import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import mmcot_mismatch as M, phase14 as P14, vlm_arm as V

B = sys.argv[1]
m = [r for f in sorted(glob.glob(f"{B}/LightChen2333_M3CoT*.parquet")) for r in pq.read_table(f).slice(0, 40).to_pylist()]
v = pq.read_table(glob.glob(f"{B}/AI4Math*.parquet")[0]).to_pylist()
calls = {"gen": 0}


def fake_gen(model, proc, P, qids, images, bs=8, max_new=256, device="cuda"):
    calls["gen"] += len(qids)
    return {q: f"It looks like option text. Therefore, the answer is ({M.OPTIONS[hash(q) % len(P[q]['choices'])]})." for q in qids}


def fake_score(model, proc, P, qids, rats, images, bs=8, device="cuda"):
    return {q: list(np.random.default_rng(len(q)).dirichlet(np.ones(len(P[q]["choices"])))) for q in qids}


V.generate, V.score = fake_gen, fake_score
for bench, (P, I) in (("m3cot", P14.load_m3cot(m)), ("mathvista", P14.load_mathvista(v[:120]))):
    with tempfile.TemporaryDirectory() as out:
        assert P14.run(bench, P, I, None, None, out, chunk=8, budget_s=0) is False
        g0 = calls["gen"]
        assert P14.run(bench, P, I, None, None, out, chunk=8) is True
        assert calls["gen"] - g0 == len(P), "each question generated exactly once"
        files = {f.replace(f"p14_{bench}_", "").replace(".json", "") for f in os.listdir(out)}
        need = {"questions", "rationales", "meta", "NONE", "ORIG_ALL", "ORIG", "E_ONLY", "E+T_TEXT_OTHER", "NO_IMAGE"}
        need |= {"G_ORIG", "G_E_ONLY", "G_WRONG"} if bench == "m3cot" else set()
        assert need <= files, need - files
        assert bench == "m3cot" or not any(f.startswith("G_") for f in files)
        meta = json.load(open(os.path.join(out, f"p14_{bench}_meta.json"))); assert meta["parse_rate"] == 1.0
        r1 = calls["gen"]; P14.run(bench, P, I, None, None, out, chunk=8); assert calls["gen"] == r1, "resume regenerated"
        print(bench, "ok:", len(P), "questions,", sorted(files))
V.generate = lambda model, proc, P, qids, images, **k: {q: "no letter here" for q in qids}
P, I = P14.load_m3cot(m)
with tempfile.TemporaryDirectory() as out:
    assert P14.run("m3cot", P, I, None, None, out) is True
    assert not os.path.exists(os.path.join(out, "p14_m3cot_NONE.json")) and os.path.exists(os.path.join(out, "p14_m3cot_meta.json"))
    print("stopping rule ok")
print("ALL PASS")
