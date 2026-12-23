"""phase12_dec.py: PLAN_v12 job for the decoder reader (text only; modern transformers, NOT the 4.30 MM-CoT env).

Reader: Qwen/Qwen2.5-0.5B (base), full fine-tuning, same training texts as the MM-CoT reader (official stage-2 source
text from utils_prompt.build_train_pair, which includes the InstructBLIP caption; no image features).
Input = source text (ends with "Answer:"); target = " The answer is (X)." (loss on target tokens only).
Readout = softmax over the option letters at the position after " The answer is (" (one forward pass per item).
Recipe (fixed now): 3 epochs, AdamW lr 1e-5, wd 0.01, linear decay with 3% warm-up, effective batch 16 (4 x 4),
grad-clip 1.0, fp16 autocast + GradScaler, gradient checkpointing, max 1024 tokens (prompt truncated from the LEFT so the
rationale end and the answer cue survive), best epoch on validation accuracy (released generated val rationales)."""
import gc, json, math, os, random, time
import numpy as np
import phase12 as P12

MODEL = "Qwen/Qwen2.5-0.5B"
CUE = " The answer is ("
LET = "ABCDE"


def letter_ids(tok):
    base = tok(CUE, add_special_tokens=False)["input_ids"]; ids = []
    for L in LET:
        e = tok(CUE + L, add_special_tokens=False)["input_ids"]
        assert e[:len(base)] == base and len(e) == len(base) + 1, (L, e, base)
        full = tok(CUE + L + ").", add_special_tokens=False)["input_ids"]      # the training target's tokens
        assert full[:len(e)] == e, (L, full, e)
        ids.append(e[-1])
    return ids


def _batch(tok, prompts, conts, max_len, device):
    """Left-pads [prompt + cont]; prompt truncated from the left. Returns ids, mask, pos, labels (cont tokens only)."""
    import torch
    rows, labs = [], []
    for p, c in zip(prompts, conts):
        pi = tok(p, add_special_tokens=False)["input_ids"]; ci = tok(c, add_special_tokens=False)["input_ids"] if c else []
        pi = pi[-(max_len - len(ci)):]
        rows.append(pi + ci); labs.append([-100] * len(pi) + ci)
    L = max(map(len, rows)); pad = tok.pad_token_id
    ids = torch.tensor([[pad] * (L - len(r)) + r for r in rows]); lab = torch.tensor([[-100] * (L - len(r)) + l for r, l in zip(rows, labs)])
    mask = (torch.arange(L)[None, :] >= torch.tensor([L - len(r) for r in rows])[:, None]).long()
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    return ids.to(device), mask.to(device), pos.to(device), lab.to(device)


def option_probs(model, tok, P, qids, srcs, lids, bs=16, max_len=1024, device="cuda"):
    """srcs: {q: source text}. Returns {q: probs over that question's options}."""
    import torch
    out = {}; order = sorted(qids, key=lambda q: len(srcs[q]))
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
        for s in range(0, len(order), bs):
            qs = order[s:s + bs]
            ids, mask, pos, _ = _batch(tok, [srcs[q] for q in qs], [CUE] * len(qs), max_len, device)   # same split as training
            lg = model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits[:, -1, :].float()
            for j, q in enumerate(qs):
                v = lg[j, lids[:len(P[q]["choices"])]]; out[q] = torch.softmax(v, -1).tolist()
    return out


def tail_loss(model, ids, mask, pos, lab):
    """Causal-LM loss on the target tokens only, computing logits for the last K+1 positions instead of all of them
    (full-sequence logits over a 152k vocabulary do not fit a 16 GB GPU). Inputs are left-padded, so every target
    sits at the end. Equal to the HF `labels=` loss (mean over non-ignored target tokens); tested on CPU."""
    import torch
    K = int((lab != -100).sum(1).max())
    lg = model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=K + 1).logits
    pred, tgt = lg[:, :-1, :].float(), lab[:, -K:]
    return torch.nn.functional.cross_entropy(pred.reshape(-1, pred.size(-1)), tgt.reshape(-1), ignore_index=-100)


def train(model, tok, pairs, epochs=3, bs=4, accum=4, lr=1e-5, wd=0.01, warm=0.03, seed=0, max_len=1024,
          device="cuda", on_epoch_end=None, log_every=50):
    import torch
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    nd = ["bias", "norm"]
    groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n.lower() for k in nd)], "weight_decay": wd},
              {"params": [p for n, p in model.named_parameters() if any(k in n.lower() for k in nd)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=lr)
    total = math.ceil(len(pairs) / (bs * accum)) * epochs; w = max(1, int(warm * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / w if s < w else max(0.0, (total - s) / (total - w)))
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    log, step = [], 0
    for ep in range(epochs):
        model.train(); perm = list(range(len(pairs))); random.Random(seed + ep).shuffle(perm); opt.zero_grad()
        nb = math.ceil(len(perm) / bs)
        for k in range(nb):
            ids_ = perm[k * bs:(k + 1) * bs]
            ids, mask, pos, lab = _batch(tok, [pairs[i][0] for i in ids_], [" " + pairs[i][1] for i in ids_], max_len, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                loss = tail_loss(model, ids, mask, pos, lab) / accum
            scaler.scale(loss).backward()
            if (k + 1) % accum == 0 or k + 1 == nb:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(); step += 1
                if step % log_every == 0: log.append((step, float(loss.item() * accum)))
        if on_epoch_end: on_epoch_end(ep + 1, model)
    model.eval(); return log


def run(arm, seed, D, OUT, model_name=MODEL, epochs=3, device="cuda", score_bs=16, save_weights=True):
    """D: dict(P, tr, va, te, gen_val, gen_test, AutoModelForCausalLM, AutoTokenizer)."""
    import torch
    import mmcot_mismatch as M
    from phase6 import wrap
    P, tr, va, te = D["P"], D["tr"], D["va"], D["te"]
    tag = f"p12dec_{arm}_s{seed}"
    path = lambda n, ext="json": os.path.join(OUT, f"{tag}_{n}.{ext}")
    save = lambda n, o: json.dump(o, open(path(n), "w"))
    acc = lambda pr, qs: 100 * float(np.mean([int(np.argmax(pr[q])) == P[q]["answer"] for q in qs]))
    pairs, stats = P12.training_texts(P, tr, arm, seed); save("train_stats", stats); print(tag, stats, flush=True)
    src = lambda qs, le, PP=None: {q: M.build_input(PP or P, q, le[q])[0] for q in qs}
    s_val = src(va, {q: wrap(D["gen_val"][q]) for q in va})
    tok = D["AutoTokenizer"].from_pretrained(model_name)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    lids = letter_ids(tok)
    torch.manual_seed(seed)
    m = D["AutoModelForCausalLM"].from_pretrained(model_name, torch_dtype=torch.float32).to(device)
    m.gradient_checkpointing_enable(); m.config.use_cache = False
    hist, best = [], {"acc": -1.0}

    def on_epoch(ep, mm):
        pv = option_probs(mm, tok, P, va, s_val, lids, bs=score_bs, device=device); a = acc(pv, va)
        hist.append({"epoch": ep, "val_acc": a}); print(f"{tag} epoch {ep}: val {a:.2f}", flush=True)
        if a > best["acc"]:
            best.update(acc=a, epoch=ep, val=pv, state={k: v.detach().cpu().clone() for k, v in mm.state_dict().items()})
    t = time.time()
    log = train(m, tok, pairs, epochs=epochs, seed=seed, device=device, on_epoch_end=on_epoch)
    m.load_state_dict(best.pop("state")); m.eval()
    if save_weights: torch.save({k: v.half() for k, v in m.state_dict().items()}, path("weights_fp16", "pt"))
    save("val", best.pop("val")); save("train_log", {"loss": log, "val_hist": hist, "best": best, "seconds": time.time() - t})
    pt = option_probs(m, tok, P, te, src(te, {q: wrap(D["gen_test"][q]) for q in te}), lids, bs=score_bs, device=device)
    save("test", pt); print(tag, "test acc", round(acc(pt, te), 2), flush=True)
    conds, perm, PP, *_ = P12.all_conditions(P, te, D["gen_test"])
    for c, le in conds.items():
        if os.path.exists(path(f"ri_{c}")): continue
        qs = list(le); t = time.time()
        save(f"ri_{c}", option_probs(m, tok, PP if c in perm else P, qs, src(qs, le, PP if c in perm else None), lids, bs=score_bs, device=device))
        print(f"{tag} {c:16s} n={len(qs)} {time.time()-t:.0f}s", flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()
