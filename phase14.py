"""phase14.py: PLAN_v14, wrong-stated-answer following in an end-to-end VLM on frontier multimodal benchmarks.
Model and protocol are PLAN_v8's (vlm_arm: Qwen2-VL-2B-Instruct, own greedy rationale ending "Therefore, the answer is
(X).", prefill scoring over option letters). Benchmarks:
  m3cot      M3CoT test split (LightChen2333/M3CoT), multiple choice, human rationales; questions with an image and <= 5 options
  mathvista  MathVista testmini (AI4Math/MathVista), multi_choice questions with <= 5 options
Conditions:
  NONE, ORIG_ALL (own rationale, all questions), ORIG / E_ONLY / E+T_TEXT_OTHER (own rationale, factorial set F, RI vlm),
  NO_IMAGE (own rationale on F, image removed), and on M3CoT the human-rationale set G:
  G_ORIG (gold rationale), G_E_ONLY (gold rationale minus its answer-stating line),
  G_WRONG (G_E_ONLY + "Therefore, the answer is (Xg)."; Xg = random option != gold, seed 0).
Outputs are saved per condition (and per generation chunk) so a later Kaggle session resumes."""
import ast, glob, io, json, os, random, re, shutil, time
import numpy as np
import mmcot_mismatch as M
import rationale_interventions as RI
import vlm_arm as V

GOLD_RE = re.compile(r"\(([A-E])\)|\b(?:option|choice|answer is|answer choice is|selection is|response is|answer:)\s*\(?([A-E])(?![a-z])", re.I)


def _img(x):
    from PIL import Image
    if x is None: return None
    if isinstance(x, dict): x = x.get("bytes")
    return Image.open(io.BytesIO(x)).convert("RGB") if isinstance(x, (bytes, bytearray)) else x


def load_m3cot(rows):
    """rows: iterable of HF dicts (test split). Returns P {id: record}, images {id: PIL}."""
    P, I = {}, {}
    for r in rows:
        ch = r["choices"] if isinstance(r["choices"], list) else ast.literal_eval(r["choices"])
        if r.get("image") is None or not (2 <= len(ch) <= len(M.OPTIONS)) or r["answer"] not in M.OPTIONS[:len(ch)]: continue
        q = r["id"]
        P[q] = {"question": r["question"], "hint": r.get("context") or "", "choices": [str(c) for c in ch],
                "answer": M.OPTIONS.index(r["answer"]), "skill": r["topic"], "subject": r["domain"], "category": r["category"], "image": "image",
                "rationale": r.get("rationale") or ""}
        I[q] = r["image"]
    return P, I


def load_mathvista(rows):
    P, I = {}, {}
    for r in rows:
        if r["question_type"] != "multi_choice": continue
        ch = r["choices"] if isinstance(r["choices"], list) else ast.literal_eval(r["choices"])
        if not (2 <= len(ch) <= len(M.OPTIONS)) or r["answer"] not in ch: continue
        if any("\\" in str(c) for c in ch): continue    # LaTeX choices break the frozen RI option substitution (re.sub repl)
        w, h = _img(r["decoded_image"]).size
        if min(w, h) < 28 or max(w, h) / min(w, h) > 200: continue    # Qwen2-VL processor rejects these (PLAN_v14 amendment 1)
        md = r["metadata"] if isinstance(r["metadata"], dict) else ast.literal_eval(r["metadata"])
        q = str(r["pid"])
        P[q] = {"question": r["question"], "hint": "", "choices": [str(c) for c in ch], "answer": ch.index(r["answer"]),
                "skill": md.get("source", "unk"), "subject": md.get("category", "unk"), "category": md.get("context", "unk"),
                "image": "image", "rationale": ""}
        I[q] = r["decoded_image"]
    return P, I


def split_gold(P, q):
    """M3CoT human rationale: the answer-stating line is the LAST line naming exactly one option letter '(X)'.
    Returns (E, k) or None. E = rationale without that line."""
    lines = [l for l in P[q]["rationale"].split("\n") if l.strip()]
    for i in range(len(lines) - 1, -1, -1):
        L = {(a or b).upper() for a, b in GOLD_RE.findall(lines[i])}
        if L:
            if len(L) != 1: return None
            k = M.OPTIONS.index(L.pop())
            return ("\n".join(lines[:i] + lines[i + 1:]).strip(), k) if k < len(P[q]["choices"]) else None
    return None


def gold_conditions(P, qids, seed=0):
    rng = random.Random(seed); C = {"G_ORIG": {}, "G_E_ONLY": {}, "G_WRONG": {}}; T = {"G_WRONG": {}}
    for q in qids:
        s = split_gold(P, q)
        if s is None or s[1] != P[q]["answer"] or not s[0]: continue
        E, k = s; xg = rng.choice([j for j in range(len(P[q]["choices"])) if j != k])
        C["G_ORIG"][q] = P[q]["rationale"].strip(); C["G_E_ONLY"][q] = E
        C["G_WRONG"][q] = E + f"\nTherefore, the answer is ({M.OPTIONS[xg]})."; T["G_WRONG"][q] = xg
    return C, T


def restore(OUT, root="/kaggle/input"):
    """Copy a previous session's outputs (attached as input) into OUT."""
    for f in glob.glob(os.path.join(root, "**", "p14_*.json"), recursive=True):
        d = os.path.join(OUT, os.path.basename(f))
        if not os.path.exists(d): shutil.copy(f, d)


def run(bench, P, imgs, model, proc, OUT, bs=8, chunk=256, device="cuda", budget_s=10.5 * 3600):
    t0 = time.time(); qs = sorted(P)
    p = lambda n: os.path.join(OUT, f"p14_{bench}_{n}.json")
    save = lambda n, o: json.dump(o, open(p(n), "w")); done = lambda n: os.path.exists(p(n)); load = lambda n: json.load(open(p(n)))
    over = lambda: time.time() - t0 > budget_s
    save("questions", {q: {k: v for k, v in P[q].items()} for q in qs})
    rats = load("rationales") if done("rationales") else {}
    for s in range(0, len(qs), chunk):
        todo = [q for q in qs[s:s + chunk] if q not in rats]
        if not todo: continue
        if over(): print("budget reached during generation; resume in a new session", flush=True); return False
        rats.update(V.generate(model, proc, P, todo, imgs, bs=bs, device=device)); save("rationales", rats)
        print(f"{bench} generated {len(rats)}/{len(qs)} ({time.time()-t0:.0f}s)", flush=True)
    parse = float(np.mean([RI.split_vlm(P, q, rats[q]) is not None for q in qs]))
    eng = RI.build(P, qs, rats, "vlm", seed=0)
    gc_, gt = gold_conditions(P, qs) if bench == "m3cot" else ({}, {})
    save("meta", {"parse_rate": parse, "F": eng["F"], "target": {c: eng["target"].get(c, {}) for c in ("ORIG", "E+T_TEXT_OTHER")},
                  "gold_target": gt, "n": len(qs)})
    print(bench, "parse rate", round(parse, 3), "| F", len(eng["F"]), "| G", len(gc_.get("G_WRONG", {})), flush=True)
    if parse < 0.70:
        print("PLAN_v14 stopping rule: parse rate < 0.70; no conditions scored", flush=True); return True
    F = eng["F"]
    conds = {"NONE": ({q: "" for q in qs}, imgs), "ORIG_ALL": ({q: rats[q] for q in qs}, imgs),
             "ORIG": (eng["cond"]["ORIG"], imgs), "E_ONLY": (eng["cond"]["E_ONLY"], imgs),
             "E+T_TEXT_OTHER": (eng["cond"]["E+T_TEXT_OTHER"], imgs), "NO_IMAGE": ({q: rats[q] for q in F}, {q: None for q in F})}
    conds.update({c: (le, imgs) for c, le in gc_.items()})
    for c, (le, im) in conds.items():
        if done(c) or not le: continue
        if over(): print("budget reached; resume in a new session", flush=True); return False
        t = time.time(); save(c, V.score(model, proc, P, list(le), le, im, bs=bs, device=device))
        print(f"{bench} {c:16s} n={len(le)} {time.time()-t:.0f}s", flush=True)
    return True
