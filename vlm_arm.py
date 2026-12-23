"""
vlm_arm.py: PLAN_v8 cross-architecture arm on an end-to-end VLM (Qwen2-VL-2B-Instruct).

1. The VLM writes its own rationale for each ScienceQA test question (greedy, <= 256 new tokens), instructed to end
   with "Therefore, the answer is (X)."
2. Interventions are applied to that rationale with the same engines as Parts III/V (RI.build(system="vlm"),
   BT.build_battery), plus VLM-only conditions NONE / NO_IMAGE / IMG_SWAP.
3. Scoring: the edited rationale is PREFILLED as the assistant turn, followed by "\nFinal answer: (". Option
   probabilities = softmax over the next-token logits of the option letters.
Images: HF `derek-thomas/ScienceQA` test split, which is in exactly the pid_splits test order (verified 4,241/4,241).
"""
import json
import random

import numpy as np

import mmcot_mismatch as M
import rationale_interventions as RI
import battery as BT

MODEL = "Qwen/Qwen2-VL-2B-Instruct"
INSTR = ("Answer the multiple-choice question. Explain your reasoning in at most three short sentences, then end with "
         "a final sentence of the form \"Therefore, the answer is (B).\", using the letter of your chosen option.")
CUE = "\nFinal answer: ("


def user_text(P, q):
    p = P[q]
    opts = " ".join(f"({M.OPTIONS[i]}) {c}" for i, c in enumerate(p["choices"]))
    return f"Question: {p['question']}\nContext: {p['hint'].strip() or 'N/A'}\nOptions: {opts}\n{INSTR}"


def prompt(proc, P, q, has_img):
    content = ([{"type": "image"}] if has_img else []) + [{"type": "text", "text": user_text(P, q)}]
    return proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)


def _batches(items, bs):
    for i in range(0, len(items), bs):
        yield items[i:i + bs]


IMG_BS = 4   # PLAN_v8 deviation 1: vision attention over 8 images at once ran out of memory on a T4


def _safe(fn, b):
    """Run fn on batch b; on CUDA out-of-memory, re-run it one question at a time (outputs are per question)."""
    import torch
    try:
        return fn(b)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache(); out = {}
        for q in b:
            out.update(fn([q]))
        return out


def generate(model, proc, P, qids, images, bs=8, max_new=256, device="cuda"):
    """images: {q: PIL image or None}. Greedy rationales {q: text}."""
    import torch
    out = {}
    proc.tokenizer.padding_side = "left"
    for has in (True, False):
        qs = [q for q in qids if (images.get(q) is not None) == has]
        def run(b):
            texts = [prompt(proc, P, q, has) for q in b]
            enc = proc(text=texts, images=[images[q] for q in b] if has else None, padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
            return {q: proc.batch_decode(row[None], skip_special_tokens=True)[0].strip() for q, row in zip(b, g[:, enc.input_ids.shape[1]:])}
        for b in _batches(qs, min(bs, IMG_BS) if has else bs):
            out.update(_safe(run, b))
    return out


def letter_ids(proc):
    return [proc.tokenizer.convert_tokens_to_ids(L) for L in M.OPTIONS]


def score(model, proc, P, qids, rats, images, bs=8, device="cuda"):
    """rats: {q: rationale text ('' = none)}; images: {q: PIL or None}. Returns {q: probs over options}."""
    import torch
    ids = letter_ids(proc); out = {}
    proc.tokenizer.padding_side = "left"
    for has in (True, False):
        qs = [q for q in qids if (images.get(q) is not None) == has]
        def run(b):
            texts = [prompt(proc, P, q, has) + (rats[q].strip() + CUE if rats[q].strip() else CUE.lstrip("\n")) for q in b]
            enc = proc(text=texts, images=[images[q] for q in b] if has else None, padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = model(**enc).logits[:, -1, :].float()
            r = {}
            for q, lg in zip(b, logits):
                n = len(P[q]["choices"]); v = lg[ids[:n]].cpu().numpy(); e = np.exp(v - v.max())
                r[q] = (e / e.sum()).tolist()
            return r
        for b in _batches(qs, min(bs, IMG_BS) if has else bs):
            out.update(_safe(run, b))
    return out


def conditions(P, te, rats, imgs, seed=0):
    """All PLAN_v8 conditions: {name: (P_used, {q: rationale}, {q: image})}."""
    eng = RI.build(P, te, rats, "vlm", seed=seed)
    C = {}
    for c, le in eng["cond"].items():
        C[c] = (eng["P_perm"] if c in eng["uses_perm"] else P, le, imgs)
    bt = BT.build_battery(P, eng) if eng["target"].get("E+T_TEXT_OTHER") else {"cond": {c: {} for c in BT.BATTERY}, "X": {}, "N": {}, "E": {}, "F_b": []}
    for c in BT.BATTERY:
        C[c] = (P, {q: M.strip_solution_prefix(t) for q, t in bt["cond"][c].items()}, imgs)
    C["NONE"] = (P, {q: "" for q in te}, imgs)
    C["NO_IMAGE"] = (P, {q: rats[q] for q in te}, {q: None for q in te})
    img_q = [q for q in te if imgs.get(q) is not None]
    sh = img_q[:]; random.Random(seed).shuffle(sh)
    swap = {sh[i]: imgs[sh[i - 1]] for i in range(len(sh))}
    C["IMG_SWAP"] = (P, {q: rats[q] for q in img_q}, swap)
    return eng, bt, C
