"""
phase6.py: PLAN_v6 jobs (LOCK-3/4).

- RMC  (recipe-matched two-stage control): FLAN-Alpaca-base + new fusion, trained on the official gold stage-2 format
        (`Solution: {gold lecture} {gold solution}`); validated and tested on the released *generated* rationales.
- IAP  (independent answer path, extra seeds): the same recipe with an empty rationale (PLAN_v4).
Both use the identical recipe: 10 epochs, lr 5e-5, batch 8, best-of-{2,4,6,8,10} on validation.
For RMC the Part III profile and the PLAN_v5 battery are re-run on the trained model.
The fusion-layer initialisation is seeded explicitly (torch.manual_seed(seed) before from_pretrained); PLAN_v4's IAP
seed 0 did not seed it (PLAN_v6 deviation note).
"""
import gc
import json
import os
import time

import numpy as np

import mmcot_mismatch as M
import mmcot_sprint as SP
import rationale_interventions as RI
import battery as BT

PROFILE = ["ORIG", "E_ONLY", "C_ONLY", "E+T_TEXT", "E+T_TEXT_OTHER", "E+T_LETTER_OTHER", "PERM", "FOREIGN_DIFF"]
BATT = ["B_NEG", "B_MENTION", "B_END_PLAIN", "B_CFIRST", "B_TWOC_XN", "B_TWOC_NX", "B_EMPTY_CWRONG"]


def wrap(r):
    return ("Solution: " + M.strip_solution_prefix(r)).strip()


def _acc(P, pr, qids):
    return 100 * float(np.mean([int(np.argmax(pr[q])) == P[q]["answer"] for q in qids]))


def run(kind, seed, C, OUT, epochs=10, bs=8, lr=5e-5, init="declare-lab/flan-alpaca-base", eval_every=2,
        do_profile=True, device="cuda", score_bs=32):
    """C: dict(P, tr, va, te, feats, name_map, gen_val, gen_test, T5, Tok). Writes {kind}_s{seed}_*.json into OUT."""
    import torch
    P, tr, va, te = C["P"], C["tr"], C["va"], C["te"]
    tag = f"{kind}_s{seed}"
    path = lambda n: os.path.join(OUT, f"{tag}_{n}.json")
    save = lambda n, o: json.dump(o, open(path(n), "w"))
    img = lambda qs: M.image_getter(qs, C["feats"], C["name_map"], "real")
    score = lambda m, tk, qs, le, PP=None: SP.option_probs(m, tk, PP or P, qs, le, img(qs), bs=score_bs, device=device)
    if kind == "rmc":
        pairs = [M.build_input(P, q, None) for q in tr]                 # official gold training format
        le_val = {q: wrap(C["gen_val"][q]) for q in va}; le_test = {q: wrap(C["gen_test"][q]) for q in te}
    elif kind == "iap":
        pairs = [M.build_input(P, q, "") for q in tr]                   # no rationale
        le_val = {q: "" for q in va}; le_test = {q: "" for q in te}
    else:
        raise ValueError(kind)
    tok = C["Tok"].from_pretrained(init)
    if not os.path.exists(path("test")):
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
        save("test", score(m, tok, te, le_test))
    else:
        m = None
    print(tag, "test acc", round(_acc(P, json.load(open(path("test"))), te), 2), flush=True)
    if kind == "rmc" and do_profile:
        if m is None:
            raise RuntimeError("profile requested but the model was not kept; rerun without the cached test file")
        eng = RI.build(P, te, C["gen_test"], "mmcot", seed=0); bt = BT.build_battery(P, eng)
        for c in PROFILE + BATT:
            if os.path.exists(path(f"ri_{c}")): continue
            le = eng["cond"][c] if c in PROFILE else bt["cond"][c]; qs = list(le)
            PP = eng["P_perm"] if c in eng["uses_perm"] else None
            t = time.time(); save(f"ri_{c}", score(m, tok, qs, le, PP)); print(f"{tag} {c:16s} n={len(qs)} {time.time()-t:.0f}s", flush=True)
    del m; gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
