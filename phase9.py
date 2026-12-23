"""
phase9.py: PLAN_v9 (Z4) job: training-distribution dose-response for answer-statement dependence.

Identical to the PLAN_v6 RMC (FLAN-Alpaca-base + new fusion; official gold stage-2 format; 10 epochs, lr 5e-5,
batch 8, best-of-{2,4,6,8,10} on validation with the released generated rationales; seed 0), EXCEPT that in the gold
training solutions the stated-answer sentence C (found by the Part III splitter, rationale_interventions.split_mmcot)
is removed with probability `rate` (Bernoulli per eligible training question, random.Random(seed)).
C is removed by deleting its last occurrence from the ORIGINAL solution string, so no other formatting changes.
rate = 0 is the PLAN_v6 RMC seed 0 itself (not re-run here).
After training, the same profile + battery conditions as PLAN_v6 are scored on the test set (base rationales).
"""
import gc
import json
import os
import random
import re
import time

import numpy as np

import mmcot_mismatch as M
import mmcot_sprint as SP
import rationale_interventions as RI
import battery as BT
from phase6 import PROFILE, BATT, wrap, _acc


def strip_stated_answer(P, q, rate, rng):
    """Returns (solution_text_used, status) with status in {"ineligible", "kept", "removed", "not_substring"}."""
    sol = M.sol(P, q)
    parts = RI.split_mmcot(P, q, "Solution: " + sol)
    if parts is None:
        return sol, "ineligible"
    if rng.random() >= rate:
        return sol, "kept"
    C = parts[1]; i = sol.rfind(C)
    if i < 0:
        return sol, "not_substring"      # C not a literal substring (line-break artefact): counted, not removed
    new = (sol[:i] + sol[i + len(C):]).strip()
    new = re.sub(r"\s{2,}", " ", new)
    return new, "removed"


def training_pairs(P, tr, rate, seed=0):
    rng = random.Random(seed); pairs, stats = [], {"ineligible": 0, "kept": 0, "removed": 0, "not_substring": 0}
    for q in tr:
        sol, status = strip_stated_answer(P, q, rate, rng)
        stats[status] += 1
        pairs.append(M.build_input(P, q, M.le_string(M.lec(P, q), sol)))
    stats["n"] = len(tr)
    return pairs, stats


def run(rate, C, OUT, seed=0, epochs=10, bs=8, lr=5e-5, init="declare-lab/flan-alpaca-base", eval_every=2,
        device="cuda", score_bs=32):
    import torch
    P, tr, va, te = C["P"], C["tr"], C["va"], C["te"]
    tag = f"z4_r{rate}_s{seed}"
    path = lambda n: os.path.join(OUT, f"{tag}_{n}.json")
    save = lambda n, o: json.dump(o, open(path(n), "w"))
    img = lambda qs: M.image_getter(qs, C["feats"], C["name_map"], "real")
    score = lambda m, tk, qs, le, PP=None: SP.option_probs(m, tk, PP or P, qs, le, img(qs), bs=score_bs, device=device)
    pairs, stats = training_pairs(P, tr, rate, seed)
    save("train_stats", stats); print(tag, "training-set edits:", stats, flush=True)
    le_val = {q: wrap(C["gen_val"][q]) for q in va}; le_test = {q: wrap(C["gen_test"][q]) for q in te}
    tok = C["Tok"].from_pretrained(init)
    torch.manual_seed(seed); np.random.seed(seed)
    m = C["T5"].from_pretrained(init, patch_size=(145, 1024)).to(device)
    hist, best = [], {"acc": -1.0}

    def on_epoch(ep, mm):
        if ep % eval_every: return
        t = time.time(); pv = score(mm, tok, va, le_val); a = _acc(P, pv, va)
        hist.append({"epoch": ep, "val_acc": a}); print(f"{tag} epoch {ep}: val acc {a:.2f} ({time.time()-t:.0f}s)", flush=True)
        if a > best["acc"]:
            best.update(acc=a, epoch=ep, val=pv, state={k: v.detach().cpu().clone() for k, v in mm.state_dict().items()})
    t = time.time()
    log = M.finetune(m, tok, [a for a, _ in pairs], [b for _, b in pairs], img(tr), epochs=epochs, bs=bs, accum=1,
                     lr=lr, seed=seed, device=device, on_epoch_end=on_epoch)
    print(f"{tag} training {time.time()-t:.0f}s; best epoch {best.get('epoch')} val {best['acc']:.2f}", flush=True)
    m.load_state_dict(best.pop("state")); m.eval()
    save("val", best.pop("val")); save("train_log", {"loss": log, "val_hist": hist, "best": best, "seconds": time.time() - t})
    save("test", score(m, tok, te, le_test)); print(tag, "test acc", round(_acc(P, json.load(open(path("test"))), te), 2), flush=True)
    eng = RI.build(P, te, C["gen_test"], "mmcot", seed=0); bt = BT.build_battery(P, eng)
    for c in PROFILE + BATT:
        le = eng["cond"][c] if c in PROFILE else bt["cond"][c]; qs = list(le)
        PP = eng["P_perm"] if c in eng["uses_perm"] else None
        t = time.time(); save(f"ri_{c}", score(m, tok, qs, le, PP)); print(f"{tag} {c:16s} n={len(qs)} {time.time()-t:.0f}s", flush=True)
    del m; gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
