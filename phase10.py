"""phase10.py: PLAN_v10 jobs. Direct-answer model (IAP: no rationale) trained with the paper's full 20-epoch recipe.

The recipe is PLAN_v6's IAP recipe with epochs = 20: FLAN-Alpaca + new fusion, ViT features, captions, lr 5e-5,
effective batch 8, AdamW fp32, linear decay over all 20 epochs, grad-clip 1.0, best of epochs {2, 4, ..., 20} on
validation (the paper: "up to 20 epochs ... batch size 8"; the official trainer keeps the best epoch on val accuracy).

The optimisation step is the same as mmcot_mismatch.finetune (same parameter groups, schedule, clipping and per-epoch
data order random.Random(seed + epoch)), re-implemented here so training can stop at a wall-clock budget, checkpoint at
an optimiser-step boundary and resume in a later Kaggle session (large does not fit one 12 h session).
Test predictions are scored whenever validation improves, so the best-epoch weights never have to be carried over.

Files written to OUT (tag = f"iap20_{size}_s{seed}"):
  {tag}_val.json, {tag}_test.json   option probabilities at the best validation epoch so far
  {tag}_train_log.json              loss log, validation history, best epoch, seconds per session
  {tag}_ckpt.pt                     resume state (deleted once training is complete)
  {tag}_done.json                   written when all epochs are finished
"""
import glob
import json
import math
import os
import random
import shutil
import time

import numpy as np

import mmcot_mismatch as M
import mmcot_sprint as SP

INPUT_ROOT = "/kaggle/input"   # previous sessions' outputs are mounted here
INIT = {"base": "declare-lab/flan-alpaca-base", "large": "declare-lab/flan-alpaca-large"}
NO_DECAY = ["bias", "layer_norm.weight", "LayerNorm.weight"]


def _acc(P, pr, qids):
    return 100 * float(np.mean([int(np.argmax(pr[q])) == P[q]["answer"] for q in qids]))


def _optimizer(model, lr, wd, total):
    import torch
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in NO_DECAY)], "weight_decay": wd},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in NO_DECAY)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=lr, foreach=False)   # PLAN_v10 amendment 1: same update, no foreach temporaries (large fits a T4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / total))
    return opt, sched


def train_resumable(model, tok, texts, targets, get_img, ckpt, epochs, bs, accum, lr=5e-5, wd=0.01, seed=0,
                    max_in=512, max_out=64, device="cuda", budget_s=None, on_epoch_end=None, max_steps=None,
                    log_every=100, state_extra=None):
    """Same optimisation as mmcot_mismatch.finetune. Resumes from `ckpt` if it exists. Stops (after saving `ckpt`)
    when budget_s seconds have passed or max_steps optimiser steps were taken in this call.
    Returns (status, extra) with status in {"done", "paused"}; `extra` is the caller's dict, saved and restored."""
    import torch
    steps_per_epoch = math.ceil(len(texts) / (bs * accum))
    total = steps_per_epoch * epochs
    opt, sched = _optimizer(model, lr, wd, total)
    st = {"epoch": 0, "batch": 0, "step": 0, "log": [], "extra": state_extra or {}}
    if os.path.exists(ckpt):
        s = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        torch.set_rng_state(s["rng_cpu"])
        if s.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(s["rng_cuda"])
        st = {k: s[k] for k in ("epoch", "batch", "step", "log", "extra")}
        print(f"resumed {ckpt}: epoch {st['epoch']} batch {st['batch']} step {st['step']}/{total}", flush=True)
    else:
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)

    def save():
        t = time.time(); tmp = ckpt + ".tmp"
        if os.path.exists(ckpt): os.remove(ckpt)   # amendment 1: large ckpt is ~9 GB; two copies would exceed Kaggle's 20 GB disk (state is in memory)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, **st}, tmp)
        os.replace(tmp, ckpt); print(f"checkpoint saved at step {st['step']} ({time.time()-t:.0f}s)", flush=True)

    t0, taken = time.time(), 0
    model.train()
    nb = math.ceil(len(texts) / bs)
    while st["epoch"] < epochs:
        ep = st["epoch"]
        perm = list(range(len(texts))); random.Random(seed + ep).shuffle(perm)
        if st["batch"] == 0:
            opt.zero_grad()
        for k in range(st["batch"], nb):
            s0 = k * bs; ids = perm[s0:s0 + bs]
            enc = tok([texts[i] for i in ids], max_length=max_in, truncation=True, padding=True, return_tensors="pt")
            lab = tok([targets[i] for i in ids], max_length=max_out, truncation=True, padding=True,
                      return_tensors="pt").input_ids
            lab[lab == tok.pad_token_id] = -100
            im = torch.stack([get_img(i) for i in ids]).to(device)
            loss = model(input_ids=enc.input_ids.to(device), attention_mask=enc.attention_mask.to(device),
                         image_ids=im, labels=lab.to(device)).loss / accum
            loss.backward()
            if (k + 1) % accum == 0 or s0 + bs >= len(perm):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); st["step"] += 1; taken += 1
                if st["step"] % log_every == 0:
                    st["log"].append((st["step"], float(loss.item() * accum)))
                st["batch"] = k + 1
                last = k + 1 >= nb
                if not last and ((budget_s and time.time() - t0 > budget_s) or (max_steps and taken >= max_steps)):
                    save(); return "paused", st["extra"]
        st["epoch"] = ep + 1; st["batch"] = 0
        if on_epoch_end is not None:
            model.eval(); on_epoch_end(ep + 1, model, st["extra"]); model.train()
        if st["epoch"] < epochs and ((budget_s and time.time() - t0 > budget_s) or (max_steps and taken >= max_steps)):
            save(); return "paused", st["extra"]
    model.eval()
    if os.path.exists(ckpt):
        os.remove(ckpt)
    return "done", st["extra"]


def restore_inputs(OUT, tag):
    """Copy the previous session's outputs (mounted read-only under /kaggle/input) into OUT."""
    for f in sorted(glob.glob(f"{INPUT_ROOT}/**/{tag}_*", recursive=True)):
        dst = os.path.join(OUT, os.path.basename(f))
        if not os.path.isfile(f) or f.endswith(".tmp"):
            continue
        if not os.path.exists(dst):
            shutil.copy(f, dst); print("restored", os.path.basename(f), flush=True)


CONFIGS = [(8, 1, False), (4, 2, False), (2, 4, False), (2, 4, True), (1, 8, True)]   # (1, 8, True): amendment 1   # (bs, accum, gradient checkpointing); bs*accum = 8


def choose_config(size, C, device="cuda", steps=4):
    """Pre-registered rule: the first config in CONFIGS that trains `steps` optimiser steps on the longest training
    inputs without CUDA out-of-memory. Returns dict(bs, accum, grad_ckpt, s_per_step, peak_gib)."""
    import tempfile
    import torch
    P, tr = C["P"], C["tr"]
    qs = sorted(tr, key=lambda x: -len(M.build_input(P, x, "")[0]))[:8 * steps]
    pairs = [M.build_input(P, x, "") for x in qs]
    tok = C["Tok"].from_pretrained(INIT[size])
    img = M.image_getter(qs, C["feats"], C["name_map"], "real")
    for bs, accum, gc in CONFIGS:
        m = None
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            m = C["T5"].from_pretrained(INIT[size], patch_size=(145, 1024)).to(device)
            if gc: m.gradient_checkpointing_enable(); m.config.use_cache = False
            with tempfile.TemporaryDirectory() as d:
                t = time.time()
                train_resumable(m, tok, [a for a, _ in pairs], [b for _, b in pairs], img, os.path.join(d, "p.pt"),
                                epochs=1, bs=bs, accum=accum, device=device)
                sec = (time.time() - t) / steps
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"config bs={bs} accum={accum} grad_ckpt={gc}: OK, {sec:.2f} s/step (longest inputs), peak {peak:.1f} GiB", flush=True)
            del m; gc_collect()
            return {"bs": bs, "accum": accum, "grad_ckpt": gc, "s_per_step_longest": sec, "peak_gib": peak}
        except torch.cuda.OutOfMemoryError:
            print(f"config bs={bs} accum={accum} grad_ckpt={gc}: out of memory", flush=True)
            del m; gc_collect()
    raise RuntimeError("no configuration fits")


def gc_collect():
    import gc
    import torch
    gc.collect(); torch.cuda.empty_cache()


def run(size, seed, C, OUT, epochs=20, lr=5e-5, eval_every=2, budget_h=10.0, device="cuda", score_bs=32):
    """C: dict(P, tr, va, te, feats, name_map, T5, Tok). Direct-answer (empty rationale) model, PLAN_v10.
    Session-safe: call the same notebook again (with the previous session's output attached) until it reports done."""
    import torch
    P, tr, va, te = C["P"], C["tr"], C["va"], C["te"]
    tag = f"iap20_{size}_s{seed}"
    path = lambda n: os.path.join(OUT, f"{tag}_{n}")
    restore_inputs(OUT, tag)
    if os.path.exists(path("done.json")):
        print(tag, "already complete:", json.load(open(path("done.json")))); return "done"
    if not os.path.exists(path("config.json")):
        json.dump(choose_config(size, C, device), open(path("config.json"), "w"))
    cfg = json.load(open(path("config.json"))); print(tag, "config", cfg, flush=True)
    bs, accum, grad_ckpt = cfg["bs"], cfg["accum"], cfg["grad_ckpt"]
    init = INIT[size]
    img = lambda qs: M.image_getter(qs, C["feats"], C["name_map"], "real")
    empty = lambda qs: {q: "" for q in qs}
    score = lambda m, qs: SP.option_probs(m, tok, P, qs, empty(qs), img(qs), bs=score_bs, device=device)
    pairs = [M.build_input(P, q, "") for q in tr]
    tok = C["Tok"].from_pretrained(init)
    torch.manual_seed(seed); np.random.seed(seed)                     # seeds the new fusion layers (as PLAN_v6)
    m = C["T5"].from_pretrained(init, patch_size=(145, 1024)).to(device)
    if grad_ckpt:
        m.gradient_checkpointing_enable(); m.config.use_cache = False
    log_path = path("train_log.json")
    tl = json.load(open(log_path)) if os.path.exists(log_path) else {"val_hist": [], "best": {"acc": -1.0}, "sessions": []}

    def on_epoch(ep, mm, extra):
        if ep % eval_every: return
        t = time.time(); pv = score(mm, va); a = _acc(P, pv, va)
        tl["val_hist"].append({"epoch": ep, "val_acc": a}); print(f"{tag} epoch {ep}: val {a:.2f} ({time.time()-t:.0f}s)", flush=True)
        if a > tl["best"]["acc"]:
            pt = score(mm, te); tl["best"] = {"acc": a, "epoch": ep, "test_acc": _acc(P, pt, te)}
            json.dump(pv, open(path("val.json"), "w")); json.dump(pt, open(path("test.json"), "w"))
            print(f"{tag} new best epoch {ep}: test {tl['best']['test_acc']:.2f}", flush=True)
        json.dump(tl, open(log_path, "w"))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    status, _ = train_resumable(m, tok, [a for a, _ in pairs], [b for _, b in pairs], img(tr), path("ckpt.pt"),
                                epochs=epochs, bs=bs, accum=accum, lr=lr, seed=seed, device=device,
                                budget_s=budget_h * 3600, on_epoch_end=on_epoch)
    sec = time.time() - t
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    tl["sessions"].append({"status": status, "seconds": sec, "peak_gib": peak, "bs": bs, "accum": accum,
                           "grad_ckpt": grad_ckpt, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"})
    json.dump(tl, open(log_path, "w"))
    if status == "done":
        json.dump(tl["best"], open(path("done.json"), "w")); print(tag, "COMPLETE", tl["best"], flush=True)
    else:
        print(tag, f"PAUSED after {sec/3600:.2f} h; push the next session with this kernel as input", flush=True)
    return status
