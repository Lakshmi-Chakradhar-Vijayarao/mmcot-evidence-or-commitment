"""
mmcot_sprint.py: rationale sampling, sequence scoring and option probabilities for the PLAN_v2 sprint.
Builds on mmcot_mismatch.py. All prompt formatting goes through the official utils_prompt.build_train_pair.
"""
import math
import random
import re

import numpy as np

import mmcot_mismatch as M


def patch_kv_cache():
    """The official T5ForMultimodalGeneration.prepare_inputs_for_generation takes `past`, but transformers 4.30 passes
    `past_key_values`, so the decoder cache is silently never used and every step re-runs the whole prefix (quadratic
    in output length). Harmless for 10-token answers, prohibitive for 300-token rationales. This passes the cache
    through; outputs are unchanged (verified against the released rationales)."""
    from model import T5ForMultimodalGeneration

    def prepare(self, decoder_input_ids, past_key_values=None, attention_mask=None, use_cache=None,
                encoder_outputs=None, **kwargs):
        if past_key_values is not None:
            decoder_input_ids = decoder_input_ids[:, -1:]
        out = {"input_ids": None, "encoder_outputs": encoder_outputs, "past_key_values": past_key_values,
               "decoder_input_ids": decoder_input_ids, "attention_mask": attention_mask, "use_cache": use_cache}
        if "image_ids" in kwargs:
            out["image_ids"] = kwargs["image_ids"]
        return out
    T5ForMultimodalGeneration.prepare_inputs_for_generation = prepare


class RepoArgsS1:
    """Stage-1 (rationale generation) prompt settings, as in the official run_inference.sh."""
    prompt_format = "QCM-E"
    use_caption = True
    options = M.OPTIONS


def stage1_input(P, q):
    from utils_prompt import build_train_pair
    src, tgt = build_train_pair(P, q, RepoArgsS1, curr_le_data=None)
    return M.norm(src), M.norm(tgt)


def split_val(P, va, seed=0):
    """V_A / V_B halves of the validation split, stratified by subject."""
    rng = random.Random(seed)
    A, B = [], []
    for subj in sorted({P[q]["subject"] for q in va}):
        qs = [q for q in va if P[q]["subject"] == subj]
        rng.shuffle(qs)
        h = len(qs) // 2
        A += qs[:h]; B += qs[h:]
    order = {q: i for i, q in enumerate(va)}
    return sorted(A, key=order.get), sorted(B, key=order.get)


def sample_passes(model, tok, texts, get_img, K, temperature, seed=0, bs=32, max_in=512, max_out=512, device="cuda"):
    """K independent ancestral-sampling passes over `texts`. Returns a list of K lists of strings."""
    import torch
    from tqdm.auto import tqdm
    lens = [len(x) for x in tok(texts, truncation=False)["input_ids"]]
    order = sorted(range(len(texts)), key=lambda i: lens[i])
    passes = []
    model.eval()
    for k in range(K):
        torch.manual_seed(seed * 1000 + k)
        out = [None] * len(texts)
        with torch.no_grad():
            for s in tqdm(range(0, len(order), bs), desc=f"sample pass {k + 1}/{K}", leave=False):
                ids = order[s:s + bs]
                enc = tok([texts[i] for i in ids], max_length=max_in, truncation=True, padding=True, return_tensors="pt")
                im = torch.stack([get_img(i) for i in ids]).to(device)
                g = model.generate(input_ids=enc.input_ids.to(device), attention_mask=enc.attention_mask.to(device),
                                   image_ids=im, max_length=max_out, do_sample=True, temperature=temperature,
                                   top_k=0, top_p=1.0)
                for i, d in zip(ids, tok.batch_decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=True)):
                    out[i] = d.strip()
        passes.append(out)
    return passes


def seq_logprob(model, tok, srcs, tgts, get_img, bs=32, max_in=512, max_out=512, device="cuda"):
    """Teacher-forced log p(tgt | src, image): returns (sum_logprob, n_tokens) arrays."""
    import torch
    from tqdm.auto import tqdm
    n = len(srcs)
    tot, cnt = np.zeros(n), np.zeros(n, dtype=int)
    order = sorted(range(n), key=lambda i: len(srcs[i]))
    model.eval()
    with torch.no_grad():
        for s in tqdm(range(0, n, bs), desc="score", leave=False):
            ids = order[s:s + bs]
            enc = tok([srcs[i] for i in ids], max_length=max_in, truncation=True, padding=True, return_tensors="pt")
            lab = tok([tgts[i] for i in ids], max_length=max_out, truncation=True, padding=True, return_tensors="pt").input_ids
            mask = lab != tok.pad_token_id
            lab_m = lab.clone(); lab_m[~mask] = -100
            im = torch.stack([get_img(i) for i in ids]).to(device)
            logits = model(input_ids=enc.input_ids.to(device), attention_mask=enc.attention_mask.to(device),
                           image_ids=im, labels=lab_m.to(device)).logits
            lp = torch.log_softmax(logits.float(), dim=-1)
            tok_lp = lp.gather(-1, lab.to(device).unsqueeze(-1)).squeeze(-1) * mask.to(device)
            for j, i in enumerate(ids):
                tot[i] = float(tok_lp[j].sum()); cnt[i] = int(mask[j].sum())
    return tot, cnt


def option_probs(model, tok, P, qids, le_map, get_img_q, bs=32, device="cuda"):
    """For each question: softmax over options of log p('The answer is (X).' | stage-2 input with rationale le_map[q])."""
    srcs, tgts, owner = [], [], []
    for qi, q in enumerate(qids):
        src = M.build_input(P, q, le_map[q])[0]
        for o in range(len(P[q]["choices"])):
            srcs.append(src); tgts.append(f"The answer is ({M.OPTIONS[o]})."); owner.append(qi)
    get = lambda i: get_img_q(owner[i])
    tot, _ = seq_logprob(model, tok, srcs, tgts, get, bs=bs, max_out=16, device=device)
    out, j = {}, 0
    for qi, q in enumerate(qids):
        k = len(P[q]["choices"]); v = tot[j:j + k]; j += k
        e = np.exp(v - v.max()); out[q] = (e / e.sum()).tolist()
    return out


def named_options(P, q, text):
    t = M.strip_solution_prefix(text).lower()
    ch = [c.strip().lower() for c in P[q]["choices"]]
    return [i for i, c in enumerate(ch) if c and re.search(r"(?<![a-z0-9])" + re.escape(c) + r"(?![a-z0-9])", t)]


def corruptions(P, qids, gen_raw, seed=0):
    """Label-free corruptions of the greedy rationale (the gold answer is never used)."""
    rng = random.Random(seed)
    out = {"swap_named": {}, "shuffled": {}, "truncated": {}, "other_question": {}}
    pool = list(qids)
    for q in qids:
        g = M.strip_solution_prefix(gen_raw[q]); ch = P[q]["choices"]; nm = named_options(P, q, gen_raw[q])
        if len(nm) == 1 and len(ch) > 1:
            alt = rng.choice([i for i in range(len(ch)) if i != nm[0]])
            sw = re.sub(r"(?i)(?<![a-z0-9])" + re.escape(ch[nm[0]].strip()) + r"(?![a-z0-9])", ch[alt].strip(), g)
        else:
            sw = g
        out["swap_named"][q] = "Solution: " + sw
        w = g.split(); rng.shuffle(w); out["shuffled"][q] = "Solution: " + " ".join(w)
        w = g.split(); out["truncated"][q] = "Solution: " + " ".join(w[: max(1, len(w) // 2)])
        o = rng.choice(pool)
        while o == q:
            o = rng.choice(pool)
        out["other_question"][q] = gen_raw[o].strip()
    return out
