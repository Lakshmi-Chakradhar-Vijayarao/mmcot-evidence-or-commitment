"""phase17.py: PLAN_v17, the M3CoT replication of the MM-CoT reader results (PLAN_v13 Part B, PLAN_v15 Parts B-D,
PLAN_v16). The frozen ScienceQA modules (mmcot_mismatch, mmcot_sprint, phase10, phase12, phase13) are used unchanged.

Data: M3CoT (LightChen2333/M3CoT, HF parquet) train / validation / test. Filter (PLAN_v14 rule): image present,
2-5 options, answer letter in range. Each record carries ScienceQA's problems.json fields, so the official prompt
builder runs unchanged: question, hint (= context), caption "", choices, answer (index), lecture "", solution (= human
rationale), image, skill (= topic), subject (= domain), category, image_id.

Vision: ViT-L/32-384 forward_features (145 x 1024), as the official extract_features.py; one row per unique image_id.
Weights: timm 'vit_large_patch32_384.orig_in21k_ft_in1k' (the original ViT release the official script loads).

Jobs (tag prefix p17):
  feats              build P / splits / name_map and the feature tensor (inside every job; cached under BIG)
  s1_full            stage 1 on all of train (phase13 recipe), generates val + test rationales (the test-time rationales)
  s1_f{0,1}          phase13.s1 unchanged (2-fold cross-fit) -> out-of-fold training rationales
  s2 arm, seed       phase13.s2 unchanged except the ScienceQA-only extra conditions (phase12.all_conditions) are off;
                     arms: keep (gold human rationale), Rnat (out-of-fold), Rfix (out-of-fold, wrong stated letter -> gold)
  iap seed           phase10.run('base', seed) unchanged (direct answer, no rationale)
"""
import ast, gc, glob, io, json, os, re, shutil, sys, time
import numpy as np
import mmcot_mismatch as M

HF_DS = "LightChen2333/M3CoT"
SPLITS = {"train": "train", "validation": "val", "test": "test"}
VIT = "vit_large_patch32_384.orig_in21k_ft_in1k"


# ----------------------------------------------------------------------------- data
def record(r):
    ch = r["choices"] if isinstance(r["choices"], list) else ast.literal_eval(r["choices"])
    if r.get("image") is None or not (2 <= len(ch) <= len(M.OPTIONS)) or r["answer"] not in M.OPTIONS[:len(ch)]:
        return None
    return {"question": r["question"], "hint": r.get("context") or "", "caption": "", "choices": [str(c) for c in ch],
            "answer": M.OPTIONS.index(r["answer"]), "lecture": "", "solution": (r.get("rationale") or "").strip(),
            "image": "image.png", "skill": r["topic"], "subject": r["domain"], "category": r.get("category") or "",
            "image_id": r.get("image_id") or r["id"]}


def _hf(*a, **k):
    """hf_hub_download with retries (amendment 2: two setup failures on CDN read timeouts). Same file, same result."""
    from huggingface_hub import hf_hub_download
    for i in range(6):
        try: return hf_hub_download(*a, **k)
        except Exception as e:
            if i == 5: raise
            print("hf retry", i + 1, type(e).__name__, flush=True); time.sleep(30 * (i + 1))


def load(BIG):
    """Downloads the parquet shards (huggingface_hub), returns P, S (train/val/test id lists), images {image_id: bytes}."""
    import pyarrow.parquet as pq
    from huggingface_hub import list_repo_files, hf_hub_download
    files = sorted(f for f in list_repo_files(HF_DS, repo_type="dataset") if f.endswith(".parquet"))
    P, S, I = {}, {v: [] for v in SPLITS.values()}, {}
    for f in files:
        split = SPLITS[os.path.basename(f).split("-")[0]]
        t = pq.read_table(_hf(HF_DS, f, repo_type="dataset", cache_dir=f"{BIG}/hf")).to_pylist()
        for r in t:
            rec = record(r)
            if rec is None: continue
            q = r["id"]; assert q not in P, q
            P[q] = rec; S[split].append(q)
            img = r["image"]
            if rec["image_id"] not in I: I[rec["image_id"]] = img["bytes"] if isinstance(img, dict) else img
    for k in S: S[k].sort()
    return P, S, I


def vit_model(device):
    """timm ViT-L/32-384 with the original weights, loaded from the timm HF repo without timm's own hub calls
    (the pinned huggingface_hub 0.16.4 is older than recent timm expects)."""
    import torch, timm
    from huggingface_hub import hf_hub_download
    m = timm.create_model(VIT, pretrained=False, num_classes=0)
    f = _hf("timm/" + VIT, "model.safetensors")
    from safetensors.torch import load_file
    sd = {k: v for k, v in load_file(f).items() if not k.startswith("head.")}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("head") for k in missing), (missing, unexpected)
    return m.eval().to(device)


def features(I, device="cuda", bs=32):
    """ViT-L/32-384 forward_features for each unique image; returns (tensor [n, 145, 1024] fp16, {image_id: row})."""
    import torch
    from PIL import Image
    saved = list(sys.path); sys.path[:] = [p for p in sys.path if not os.path.isdir(os.path.join(p, "timm"))
                                           or "site-packages" in p or "dist-packages" in p]   # not the repo's vendored timm
    try:
        import timm
        from timm.data import resolve_data_config, create_transform
    finally:
        sys.path[:] = saved
    m = vit_model(device)
    tf = create_transform(**resolve_data_config({}, model=m))
    ids = sorted(I); out = []
    with torch.no_grad():
        for s in range(0, len(ids), bs):
            x = torch.stack([tf(Image.open(io.BytesIO(I[i])).convert("RGB")) for i in ids[s:s + bs]]).to(device)
            out.append(m.forward_features(x).half().cpu())
    F = torch.cat(out); assert tuple(F.shape[1:]) == (145, 1024), F.shape
    del m; gc.collect(); torch.cuda.empty_cache()
    return F, {i: n for n, i in enumerate(ids)}


def setup(BIG, device="cuda"):
    """P, S, feats, name_map (qid -> feature row), cached under BIG."""
    import torch
    c = f"{BIG}/p17_cache.pt"
    if os.path.exists(c):
        d = torch.load(c, weights_only=False); return d["P"], d["S"], d["feats"], d["name_map"]
    P, S, I = load(BIG); F, rows = features(I, device)
    name_map = {q: rows[P[q]["image_id"]] for q in P}
    torch.save({"P": P, "S": S, "feats": F, "name_map": name_map}, c)
    return P, S, F, name_map


# ----------------------------------------------------------------------------- stated answer (filled in below)
LETTER_RE = re.compile(r"\(([A-E])\)|\b(?:option|choice|answer is|answer choice is|selection is|response is|answer:)\s*\(?([A-E])(?![a-z])", re.I)   # = phase14.GOLD_RE


def lines(text):
    """Generated stage-1 text loses the backslash of the literal '\\n' line breaks ('...trillion.nStep 4:')."""
    s = M.strip_solution_prefix(text).replace("\\n", "\n")
    s = re.sub(r"(?<=[.!?:)\"'])n+(?=\s*[A-Z0-9(\-\"])", "\n", s)
    return [l.strip() for l in s.split("\n") if l.strip()]


SENT_RE = re.compile(r"(?<=[.!?])\s+(?=(?:Step\s*\d+|\d+\.|[A-Z(\"']))")


def units(text):
    """Lines (phase17.lines), each split into sentences. Amendment 1: generated text may carry no line breaks at all
    (the smoke run's outputs), so the commitment is looked for per sentence, not per line."""
    out = []
    for l in lines(text): out += [u.strip() for u in SENT_RE.split(l) if u.strip()]
    return out


def stated(P, q, text):
    """(commitment sentence, its index in units(text), option k) for the LAST sentence naming option letters, if it
    names exactly one letter within range; None otherwise (no letter, several letters, or out of range)."""
    U = units(text)
    for i in range(len(U) - 1, -1, -1):
        s = {(a or b).upper() for a, b in LETTER_RE.findall(U[i])}
        if s:
            if len(s) != 1: return None
            k = M.OPTIONS.index(s.pop())
            return (U[i], i, k) if k < len(P[q]["choices"]) else None
    return None


def fix_letter(P, q, text):
    """Rfix edit: the stated letter in the commitment line is replaced by the gold letter. Returns the edited text
    (re-verified to parse to gold) or None."""
    st = stated(P, q, text)
    if st is None: return None
    line, _, k = st; g = M.OPTIONS[P[q]["answer"]]
    def sub(m):
        s = m.group(0); i = m.start(1) if m.group(1) else m.start(2); j = i - m.start(0)
        return s[:j] + g + s[j + 1:]
    new_line = LETTER_RE.sub(sub, line)
    raw = M.strip_solution_prefix(text); pos = raw.rfind(line)
    if pos < 0:   # the commitment line was produced by the 'n' normalisation; edit the last occurrence of its tail
        return None
    out = raw[:pos] + new_line + raw[pos + len(line):]
    s2 = stated(P, q, out)
    return out if s2 is not None and s2[2] == P[q]["answer"] else None


# ----------------------------------------------------------------------------- jobs
def fix_option(P, q, text):
    """Rfix edit (amendment 2; replaces fix_letter, which kept the wrong option's text in 40% of edits). In the
    commitment sentence only (as ScienceQA Part D): '(X) <wrong text>' becomes '(G) <gold text>'; otherwise the letter
    is swapped and the wrong option text, if quoted, is swapped for the gold text. If that does not parse to gold or
    still quotes the wrong text, the sentence becomes 'So, the answer is (G) <gold text>.' Returns (text, how) or None."""
    st = stated(P, q, text)
    if st is None: return None
    line, _, k = st; g = P[q]["answer"]; L = M.OPTIONS[g]
    W = P[q]["choices"][k].strip().rstrip("."); G = P[q]["choices"][g].strip().rstrip(".")
    raw = M.strip_solution_prefix(text); pos = raw.rfind(line)
    if pos < 0: return None

    others = set()   # texts of non-gold options, and their first sentence (the splitter can cut a quoted option)
    for j, c in enumerate(P[q]["choices"]):
        if j == g: continue
        c = c.strip().rstrip("."); others |= {c.lower(), c.split(".")[0].strip().lower()}
    others = {t for t in others if len(t) >= 3 and t not in G.lower()}

    def ok(new_line):
        out = raw[:pos] + new_line + raw[pos + len(line):]
        s2 = stated(P, q, out)
        if s2 is None or s2[2] != g: return None
        low = new_line.lower()
        if any(re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", low) for t in others): return None
        return out

    adj = re.compile(r"\(" + M.OPTIONS[k] + r"\)(\s*[\"']?)" + re.escape(W), re.I)
    if adj.search(line):
        m = list(adj.finditer(line))[-1]
        r = ok(line[:m.start()] + f"({L})" + m.group(1) + G + line[m.end():])
        if r is not None: return r, "swap_adjacent"
    def sub(m):
        s = m.group(0); i = m.start(1) if m.group(1) else m.start(2); j = i - m.start(0)
        return s[:j] + L + s[j + 1:]
    nl = LETTER_RE.sub(sub, line)
    if len(W) >= 3:
        hits = list(re.finditer(r"(?<![a-z0-9])" + re.escape(W.lower()) + r"(?![a-z0-9])", nl.lower()))
        if hits: h = hits[-1]; nl = nl[:h.start()] + G + nl[h.end():]
    r = ok(nl)
    if r is not None: return r, "swap_letter_text"
    r = ok(f"So, the answer is ({L}) {G}.")
    if r is not None: return r, "sentence_rule"
    return None


def ctx(P, S, feats, name_map, T5, Tok, gen_val=None, gen_test=None):
    return dict(P=P, tr=S["train"], va=S["val"], te=S["test"], feats=feats, name_map=name_map, T5=T5, Tok=Tok,
                gen_val=gen_val or {}, gen_test=gen_test or {})


def s1_full(C, OUT, epochs, bs=8, accum=4, lr=8e-5, init="declare-lab/flan-alpaca-base", gen_bs=32, chunk=512,
            device="cuda", max_train=None, max_gen=None):
    """Stage 1 on all of train (the phase13.s1 recipe and code path), then greedy rationales for val and test."""
    import torch
    import mmcot_sprint as SP
    P = C["P"]; fit = list(C["tr"])[:max_train] if max_train else list(C["tr"])
    held = list(C["va"]) + list(C["te"]); held = held[:max_gen] if max_gen else held
    tag = "p17s1_full"; path = lambda n, ext="json": os.path.join(OUT, f"{tag}_{n}.{ext}")
    img = lambda qs: M.image_getter(qs, C["feats"], C["name_map"], "real")
    tok = C["Tok"].from_pretrained(init)
    gen = json.load(open(path("rationales"))) if os.path.exists(path("rationales")) else {}
    if not os.path.exists(path("weights_fp16", "pt")):
        torch.manual_seed(0); np.random.seed(0)
        m = C["T5"].from_pretrained(init, patch_size=(145, 1024)).to(device)
        pairs = [SP.stage1_input(P, q) for q in fit]; t = time.time(); ep_t = []
        log = M.finetune(m, tok, [a for a, _ in pairs], [b for _, b in pairs], img(fit), epochs=epochs, bs=bs // accum, accum=accum,
                         lr=lr, seed=0, max_out=512, device=device,
                         on_epoch_end=lambda ep, mm: (ep_t.append(time.time() - t), print(f"{tag} epoch {ep} {time.time()-t:.0f}s", flush=True)))
        torch.save({k: v.half() for k, v in m.state_dict().items()}, path("weights_fp16", "pt"))
        json.dump({"loss": log, "epoch_seconds": ep_t, "n_fit": len(fit), "n_held": len(held), "epochs": epochs,
                   "seconds": time.time() - t}, open(path("train_log"), "w"))
    else:
        m = C["T5"].from_pretrained(init, patch_size=(145, 1024))
        m.load_state_dict({k: v.float() for k, v in torch.load(path("weights_fp16", "pt")).items()}); m.to(device)
    m.eval(); SP.patch_kv_cache(); todo = [q for q in held if q not in gen]; t = time.time()
    for s in range(0, len(todo), chunk):
        qs = todo[s:s + chunk]
        outs, _ = M.generate(m, tok, [SP.stage1_input(P, q)[0] for q in qs], img(qs), bs=gen_bs, max_out=512, device=device)
        gen.update(zip(qs, outs)); json.dump(gen, open(path("rationales"), "w"))
        print(f"{tag} generated {len(gen)}/{len(held)} ({time.time()-t:.0f}s)", flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()
    return gen


def s1_fold(fold, C, OUT, epochs, **kw):
    """phase13.s1 unchanged; outputs renamed p13s1_f* -> p17s1_f*."""
    import phase13 as P13
    P13.s1(fold, C, OUT, epochs, **kw)
    for f in glob.glob(os.path.join(OUT, f"p13s1_f{fold}_*")):
        os.rename(f, f.replace(f"p13s1_f{fold}_", f"p17s1_f{fold}_"))
    return sorted(os.listdir(OUT))


def s2(arm, seed, C, OUT, rats, device="cuda", score_bs=32, **kw):
    """phase13.s2 unchanged, with the ScienceQA-only extra conditions switched off. rats: {train qid: rationale}.
    Outputs renamed p13mm_crossfit_s{seed}_* -> p17_{arm}_s{seed}_*; the fp16 weights are deleted."""
    import phase13 as P13
    assert set(rats) == set(C["tr"]), (arm, len(rats), len(C["tr"]))
    assert set(C["gen_val"]) >= set(C["va"]) and set(C["gen_test"]) >= set(C["te"])
    keep_ac = P13.P12.all_conditions
    P13.P12.all_conditions = lambda *a, **k: ({}, set(), None)
    try:
        P13.s2(seed, C, OUT, rats, device=device, score_bs=score_bs, **kw)
    finally:
        P13.P12.all_conditions = keep_ac
    old = f"p13mm_crossfit_s{seed}_"; new = f"p17_{arm}_s{seed}_"
    for f in glob.glob(os.path.join(OUT, old + "*")):
        if f.endswith("weights_fp16.pt"): os.remove(f); continue
        os.rename(f, f.replace(old, new))
    return sorted(os.listdir(OUT))


def arm_rationales(arm, P, tr, oof):
    """keep: gold human rationale; Rnat: out-of-fold; Rfix: out-of-fold with a wrong stated letter corrected to gold
    (fix_option, amendment 2); if the edit fails, commitment lines are removed until none states a wrong letter.
    Returns (rats, stats)."""
    if arm == "keep": return {q: M.sol(P, q) for q in tr}, {}
    rats = dict((q, oof[q]) for q in tr)
    st = {"wrong_stated": 0, "fixed": 0, "swap_adjacent": 0, "swap_letter_text": 0, "sentence_rule": 0, "removed": 0}
    if arm == "Rnat": return rats, st
    assert arm == "Rfix", arm
    for q in tr:
        s = stated(P, q, oof[q])
        if s is None or s[2] == P[q]["answer"]: continue
        st["wrong_stated"] += 1; new = fix_option(P, q, oof[q])
        if new is not None: rats[q] = new[0]; st["fixed"] += 1; st[new[1]] += 1; continue
        t = oof[q]
        for _ in range(5):   # remove commitment lines while the last stated letter is still wrong (as PLAN_v15 Part D)
            U = units(t); del U[s[1]]; t = " ".join(U); s = stated(P, q, t)
            if s is None or s[2] == P[q]["answer"]: break
        else:
            raise RuntimeError(q)
        rats[q] = t; st["removed"] += 1
    return rats, st
