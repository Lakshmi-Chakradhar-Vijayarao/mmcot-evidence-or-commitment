"""
mmcot_mismatch.py — Train–test context mismatch in Multimodal-CoT (Zhang et al., TMLR 2024, arXiv:2302.00923).

All experiment logic lives here so it can be unit-tested on CPU and imported by the Kaggle notebook.
Text formatting is delegated to the official repo's `utils_prompt.build_train_pair`, so every input
string is byte-identical to what the released model saw in training / at test time.

Conditions (all use the released mm-cot-base answer checkpoint unless stated):
  Part A (diagnosis, 2x2; "gold" cells are oracle analyses, not methods)
    A_goldlec_goldsol   Solution: {gold lecture} {gold solution}      == the training input
    A_nolec_goldsol     Solution: {gold solution}
    A_goldlec_gensol    Solution: {gold lecture} {generated solution}  (upper bound for Part B)
    BASE                stage-1 generated rationale exactly as the official pipeline passes it
  Part B (inference-time repair + controls; extra text inserted only where the retrieved lecture is non-empty)
    B_retrieved         Solution: {TF-IDF 1-NN training lecture} {generated solution}   <- the method
    B_nearmiss          lecture from same subject, different skill
    B_othersubj         lecture from a different subject
    B_shuffled          retrieved lecture with its words shuffled (same words/length, no meaning)
  Image checks (BASE text): IMG_blank (zero features for every question), IMG_swap (features of another image question)
  Part C-lite (training-time repair): continue training the answer checkpoint on the VALIDATION split
    C0_trainformat      val inputs = gold lecture + gold solution (controls for extra data/steps)
    C1_nolec_gold       val inputs = gold solution only (format matched)
    C2_generated        val inputs = stage-1 GENERATED val rationales (fully test-matched)
"""
import collections
import json
import math
import random
import re

import numpy as np

OPTIONS = ["A", "B", "C", "D", "E"]
ANS_RE = re.compile(r"The answer is \(([A-Z])\)")


class RepoArgs:
    """The subset of the official repo's argparse namespace that build_train_pair reads."""
    prompt_format = "QCMG-A"
    use_caption = True
    options = OPTIONS


# ----------------------------------------------------------------------------- text helpers
def norm(s):
    """The repo's dataset applies ' '.join(text.split()) before tokenising."""
    return " ".join(str(s).split())


def lec(P, q):
    """Same transformation as utils_prompt.get_lecture_text."""
    return P[q]["lecture"].replace("\n", "\\n")


def sol(P, q):
    """Same transformation as utils_prompt.get_solution_text."""
    return P[q]["solution"].replace("\n", "\\n")


def le_string(lecture, solution):
    """Layout of the answer-stage training input: 'Solution: {lecture} {solution}'."""
    return f"Solution: {lecture} {solution}"


def strip_solution_prefix(pred):
    s = pred.strip()
    return s[len("Solution:"):].strip() if s.startswith("Solution:") else s


def extract(pred):
    """Repo's extract_ans: exactly one 'The answer is (X)' match, else failure (None)."""
    r = ANS_RE.findall(pred)
    return r[0] if len(r) == 1 else None


def gold_letter(P, q):
    return OPTIONS[P[q]["answer"]]


def build_input(P, q, le):
    """Answer-stage input for question q with rationale string `le`, via the official prompt builder."""
    from utils_prompt import build_train_pair  # official repo on sys.path
    src, tgt = build_train_pair(P, q, RepoArgs, curr_le_data=le)
    return norm(src), norm(tgt)


def add_captions(P, captions):
    for q in P:
        P[q]["caption"] = captions.get(q, "")


# ----------------------------------------------------------------------------- retrieval
def qtext(P, q):
    p = P[q]
    return p["question"] + " " + p["hint"] + " " + " ".join(p["choices"])


def tfidf_retrieve(P, train_qids, query_qids):
    """1-nearest training question by TF-IDF cosine over question+hint+choices (train-only fit). Returns {q: train_qid}."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform([qtext(P, q) for q in train_qids])
    Xq = vec.transform([qtext(P, q) for q in query_qids])
    nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(Xtr)
    _, idx = nn.kneighbors(Xq)
    return {q: train_qids[i[0]] for q, i in zip(query_qids, idx)}


# ----------------------------------------------------------------------------- conditions
def build_text_conditions(P, train_qids, test_qids, gen_raw, seed=0):
    """
    gen_raw: {qid: stage-1 generated rationale string exactly as released (e.g. 'Solution: ...')}.
    Returns (conds, meta): conds = {name: {qid: le_string}}, meta = retrieval diagnostics.
    """
    rng = random.Random(seed)
    nn = tfidf_retrieve(P, train_qids, test_qids)
    retr = {q: lec(P, nn[q]) for q in test_qids}
    gen = {q: strip_solution_prefix(gen_raw[q]) for q in test_qids}

    # pools of non-empty training lectures for controls
    by_subj = collections.defaultdict(list)          # subject -> [(category, lecture)]
    for t in train_qids:
        L = lec(P, t)
        if L.strip():
            by_subj[P[t]["subject"]].append((P[t]["category"], L))
    for k in by_subj:                                  # de-duplicate, keep deterministic order
        by_subj[k] = sorted(set(by_subj[k]))

    conds = {k: {} for k in ["BASE", "A_goldlec_goldsol", "A_nolec_goldsol", "A_goldlec_gensol",
                             "B_retrieved", "B_nearmiss", "B_othersubj", "B_shuffled"]}
    n_nearmiss_fallback = 0
    for q in test_qids:
        g_lec, g_sol, g = lec(P, q), sol(P, q), gen[q]
        conds["BASE"][q] = gen_raw[q].strip()          # exactly what the official pipeline feeds
        conds["A_goldlec_goldsol"][q] = le_string(g_lec, g_sol)
        conds["A_nolec_goldsol"][q] = le_string("", g_sol)
        conds["A_goldlec_gensol"][q] = le_string(g_lec, g)
        r = retr[q]
        if not r.strip():                              # nothing retrieved -> all B conditions == baseline text
            for k in ["B_retrieved", "B_nearmiss", "B_othersubj", "B_shuffled"]:
                conds[k][q] = le_string("", g)
            continue
        conds["B_retrieved"][q] = le_string(r, g)
        subj, cat = P[q]["subject"], P[q]["category"]
        near = [L for c, L in by_subj[subj] if c != cat and L != r]
        if not near:
            n_nearmiss_fallback += 1
            near = [L for s in by_subj if s != subj for _, L in by_subj[s]]
        conds["B_nearmiss"][q] = le_string(rng.choice(near), g)
        other = [L for s in by_subj if s != subj for _, L in by_subj[s]]
        conds["B_othersubj"][q] = le_string(rng.choice(other), g)
        w = r.split()
        rng.shuffle(w)
        conds["B_shuffled"][q] = le_string(" ".join(w), g)

    nonempty = [q for q in test_qids if lec(P, q).strip()]
    meta = {
        "retrieval_exact_gold_lecture_rate": float(np.mean([retr[q] == lec(P, q) for q in nonempty])),
        "retrieved_nonempty_rate": float(np.mean([bool(retr[q].strip()) for q in test_qids])),
        "nearmiss_fallback_count": n_nearmiss_fallback,
        "baseline_preds_with_solution_prefix": float(np.mean([gen_raw[q].strip().startswith("Solution:") for q in test_qids])),
    }
    return conds, meta, retr


def strata(P, qids, gen_raw, train_qids, has_img):
    """Per-question analysis labels."""
    train_texts = {qtext(P, t) for t in train_qids}
    out = {}
    for q in qids:
        p = P[q]
        gtxt = strip_solution_prefix(gen_raw[q]).lower()
        correct_txt = p["choices"][p["answer"]].strip().lower()
        wrong_txts = [c.strip().lower() for i, c in enumerate(p["choices"]) if i != p["answer"]]
        g = int(re.sub(r"\D", "", p["grade"]) or 0)
        out[q] = {
            "has_img": q in has_img,
            "subject": p["subject"],
            "grade_band": "G1-6" if g <= 6 else "G7-12",
            "gold_lecture_empty": not p["lecture"].strip(),
            "gen_mentions_correct": bool(correct_txt) and correct_txt in gtxt,
            "gen_mentions_only_wrong": (not (bool(correct_txt) and correct_txt in gtxt))
                                       and any(w and w in gtxt for w in wrong_txts),
            "dup_of_train": qtext(P, q) in train_texts,
        }
    return out


# ----------------------------------------------------------------------------- statistics
def correctness(P, qids, preds):
    """preds: {qid: raw answer-stage output}. Extraction failure counts as wrong (strict)."""
    return np.array([extract(preds[q]) == gold_letter(P, q) for q in qids], dtype=bool)


def mcnemar_exact(a, b):
    """Exact two-sided McNemar on paired boolean correctness vectors a (reference) and b (treatment)."""
    from scipy.stats import binomtest
    n01 = int(np.sum(a & ~b))   # ref right, treatment wrong
    n10 = int(np.sum(~a & b))   # ref wrong, treatment right
    p = binomtest(n10, n01 + n10, 0.5).pvalue if (n01 + n10) > 0 else 1.0
    return {"ref_only": n01, "treat_only": n10, "p": float(p)}


def paired_bootstrap(a, b, n=10000, seed=0):
    """95% CI of mean(b) - mean(a) in percentage points, resampling questions."""
    rng = np.random.default_rng(seed)
    a = a.astype(float); b = b.astype(float); d = b - a
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boots = d[idx].mean(axis=1) * 100
    return float(d.mean() * 100), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def holm(pvals):
    """Holm–Bonferroni adjusted p-values. pvals: {name: p}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adj, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fit_lecture_condition(P, qids, cond, gen_raw, retrieved, tok, max_len=512):
    """Secondary condition B_retrieved_fit: trim the retrieved lecture (from its end) so the full input,
    including the generated solution and the 'Answer:' cue, fits in max_len tokens. Returns (cond_map, n_trimmed)."""
    out, n_trim = {}, 0
    for q in qids:
        le = cond[q]
        src = build_input(P, q, le)[0]
        if len(tok(src).input_ids) <= max_len or not retrieved[q].strip():
            out[q] = le
            continue
        g = strip_solution_prefix(gen_raw[q])
        words = retrieved[q].split()
        lo, hi = 0, len(words)                       # binary search the longest lecture prefix that fits
        while lo < hi:
            mid = (lo + hi + 1) // 2
            s = build_input(P, q, le_string(" ".join(words[:mid]), g))[0]
            lo, hi = (mid, hi) if len(tok(s).input_ids) <= max_len else (lo, mid - 1)
        out[q] = le_string(" ".join(words[:lo]), g)
        n_trim += 1
    return out, n_trim


# ----------------------------------------------------------------------------- image features
def image_getter(qids, feats, name_map, mode, shape=(145, 1024), seed=0):
    """Returns f(i) -> torch.FloatTensor[145,1024] for the i-th qid under mode in {'real','blank','swap'}."""
    import torch
    zero = torch.zeros(shape)
    src = {q: int(name_map[q]) for q in qids if q in name_map}
    if mode == "swap":                                 # derangement over image questions
        img_q = [q for q in qids if q in src]
        rng = random.Random(seed); sh = img_q[:]; rng.shuffle(sh)
        mapping = {sh[i]: src[sh[i - 1]] for i in range(len(sh))}
        src = mapping

    def get(i):
        q = qids[i]
        if mode == "blank" or q not in src:
            return zero
        return feats[src[q]].float()
    return get


# ----------------------------------------------------------------------------- GPU: inference / fine-tuning
def generate(model, tok, texts, get_img, bs=32, max_in=512, max_out=64, pad_to_max=False, device="cuda"):
    """Greedy decoding (deterministic). Returns (outputs, n_truncated)."""
    import torch
    from tqdm.auto import tqdm
    lens = [len(x) for x in tok(texts, truncation=False)["input_ids"]]
    n_trunc = int(sum(l > max_in for l in lens))
    order = sorted(range(len(texts)), key=lambda i: lens[i])
    out = [None] * len(texts)
    model.eval()
    with torch.no_grad():
        for s in tqdm(range(0, len(order), bs), leave=False):
            ids = order[s:s + bs]
            enc = tok([texts[i] for i in ids], max_length=max_in, truncation=True,
                      padding="max_length" if pad_to_max else True, return_tensors="pt")
            im = torch.stack([get_img(i) for i in ids]).to(device)
            g = model.generate(input_ids=enc.input_ids.to(device), attention_mask=enc.attention_mask.to(device),
                               image_ids=im, max_length=max_out)
            dec = tok.batch_decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            for i, d in zip(ids, dec):
                out[i] = d.strip()
    return out, n_trunc


def finetune(model, tok, texts, targets, get_img, epochs=2, bs=4, accum=2, lr=5e-5, wd=0.01, seed=0,
             max_in=512, max_out=64, device="cuda", log_every=100, on_epoch_end=None):
    """Continue training (fp32 AdamW, linear decay, HF-style no decay on bias/LayerNorm). Returns loss log.
    on_epoch_end(epoch_number, model) is called after each epoch (model in train mode is restored afterwards)."""
    import torch
    from tqdm.auto import tqdm
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    no_decay = ["bias", "layer_norm.weight", "LayerNorm.weight"]
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": wd},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=lr)
    steps_per_epoch = math.ceil(len(texts) / (bs * accum))
    total = steps_per_epoch * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / total))
    model.train()
    log, step = [], 0
    for ep in range(epochs):
        perm = list(range(len(texts))); random.Random(seed + ep).shuffle(perm)
        opt.zero_grad()
        for k, s in enumerate(tqdm(range(0, len(perm), bs), desc=f"epoch {ep + 1}", leave=False)):
            ids = perm[s:s + bs]
            enc = tok([texts[i] for i in ids], max_length=max_in, truncation=True, padding=True, return_tensors="pt")
            lab = tok([targets[i] for i in ids], max_length=max_out, truncation=True, padding=True,
                      return_tensors="pt").input_ids
            lab[lab == tok.pad_token_id] = -100
            im = torch.stack([get_img(i) for i in ids]).to(device)
            loss = model(input_ids=enc.input_ids.to(device), attention_mask=enc.attention_mask.to(device),
                         image_ids=im, labels=lab.to(device)).loss / accum
            loss.backward()
            if (k + 1) % accum == 0 or s + bs >= len(perm):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % log_every == 0:
                    log.append((step, float(loss.item() * accum)))
        if on_epoch_end is not None:
            model.eval(); on_epoch_end(ep + 1, model); model.train()
    model.eval()
    return log
