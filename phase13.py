"""phase13.py: PLAN_v13 Part B jobs (cross-fitted stage-2 training), MM-CoT reader, transformers 4.30.

Stage 1 (job s1, one per fold k in {0, 1}):
  Train a stage-1 rationale model (FLAN-Alpaca-base + fusion, official QCM-E format, official base recipe lr 8e-5,
  batch 8, output length 512) on training half H[1-k], then greedily generate rationales for training half H[k]
  (questions it never saw). Halves: the training split, stratified by subject, seed 0 (split_train).
  Epochs: EPOCHS_S1 (frozen in PLAN_v13 from the measured smoke run). Generation is saved in chunks and resumes.
Stage 2 (job s2, one per seed):
  The PLAN_v12 MM-CoT-reader recipe (10 epochs, lr 5e-5, batch 8, best of even epochs on validation with the released
  generated rationales), but every training question's rationale is the out-of-fold stage-1 rationale, in the test-time
  format ('Solution: ...'), with the gold answer as target. Scored on test with real image features and with blank
  image features (IMG_blank), plus all PLAN_v12 conditions."""
import gc, json, os, random, time
import numpy as np
import mmcot_mismatch as M
import mmcot_sprint as SP
import phase12 as P12
from phase6 import wrap, _acc


def split_train(P, tr, seed=0):
    """Two halves of the training split, stratified by subject, in training-split order."""
    rng = random.Random(seed); H = ([], [])
    for subj in sorted({P[q]["subject"] for q in tr}):
        qs = [q for q in tr if P[q]["subject"] == subj]; rng.shuffle(qs); h = len(qs) // 2
        H[0].extend(qs[:h]); H[1].extend(qs[h:])
    order = {q: i for i, q in enumerate(tr)}
    return tuple(sorted(x, key=order.get) for x in H)


def s1(fold, C, OUT, epochs, bs=8, accum=4, lr=8e-5, init="declare-lab/flan-alpaca-base", gen_bs=32, chunk=512,
       device="cuda", max_train=None, max_gen=None):
    import torch
    P, tr = C["P"], C["tr"]; H = split_train(P, tr); fit, held = H[1 - fold], H[fold]
    if max_train: fit = fit[:max_train]
    if max_gen: held = held[:max_gen]
    tag = f"p13s1_f{fold}"; path = lambda n, ext="json": os.path.join(OUT, f"{tag}_{n}.{ext}")
    img = lambda qs: M.image_getter(qs, C["feats"], C["name_map"], "real")
    tok = C["Tok"].from_pretrained(init)
    gen = json.load(open(path("rationales"))) if os.path.exists(path("rationales")) else {}
    if not os.path.exists(path("weights_fp16", "pt")):
        torch.manual_seed(fold); np.random.seed(fold)
        m = C["T5"].from_pretrained(init, patch_size=(145, 1024)).to(device)
        pairs = [SP.stage1_input(P, q) for q in fit]; t = time.time()
        ep_t = []
        log = M.finetune(m, tok, [a for a, _ in pairs], [b for _, b in pairs], img(fit), epochs=epochs, bs=bs // accum, accum=accum,
                         lr=lr, seed=fold, max_out=512, device=device,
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


def crossfit_pairs(P, tr, oof):
    """Stage-2 training pairs: out-of-fold rationale in the test-time format, gold answer target."""
    miss = [q for q in tr if q not in oof]
    if miss: raise ValueError(f"{len(miss)} training questions have no out-of-fold rationale")
    return [M.build_input(P, q, wrap(oof[q])) for q in tr]


def s2(seed, C, OUT, oof, epochs=10, bs=8, lr=5e-5, init="declare-lab/flan-alpaca-base", eval_every=2,
       device="cuda", score_bs=32):
    import torch
    P, tr, va, te = C["P"], C["tr"], C["va"], C["te"]
    tag = f"p13mm_crossfit_s{seed}"; path = lambda n, ext="json": os.path.join(OUT, f"{tag}_{n}.{ext}")
    save = lambda n, o: json.dump(o, open(path(n), "w"))
    img = lambda qs, mode="real": M.image_getter(qs, C["feats"], C["name_map"], mode)
    score = lambda m, qs, le, PP=None, mode="real": SP.option_probs(m, tok, PP or P, qs, le, img(qs, mode), bs=score_bs, device=device)
    pairs = crossfit_pairs(P, tr, oof)
    le_val = {q: wrap(C["gen_val"][q]) for q in va}; le_test = {q: wrap(C["gen_test"][q]) for q in te}
    tok = C["Tok"].from_pretrained(init)
    torch.manual_seed(seed); np.random.seed(seed)
    m = C["T5"].from_pretrained(init, patch_size=(145, 1024)).to(device)
    hist, best = [], {"acc": -1.0}

    def on_epoch(ep, mm):
        if ep % eval_every: return
        pv = score(mm, va, le_val); a = _acc(P, pv, va); hist.append({"epoch": ep, "val_acc": a})
        print(f"{tag} epoch {ep}: val {a:.2f}", flush=True)
        if a > best["acc"]:
            best.update(acc=a, epoch=ep, val=pv, state={k: v.detach().cpu().clone() for k, v in mm.state_dict().items()})
    t = time.time()
    log = M.finetune(m, tok, [a for a, _ in pairs], [b for _, b in pairs], img(tr), epochs=epochs, bs=bs, accum=1,
                     lr=lr, seed=seed, device=device, on_epoch_end=on_epoch)
    m.load_state_dict(best.pop("state")); m.eval()
    torch.save({k: v.half() for k, v in m.state_dict().items()}, path("weights_fp16", "pt"))
    save("val", best.pop("val")); save("train_log", {"loss": log, "val_hist": hist, "best": best, "seconds": time.time() - t})
    save("test", score(m, te, le_test)); print(tag, "test acc", round(_acc(P, json.load(open(path("test"))), te), 2), flush=True)
    save("test_IMG_blank", score(m, te, le_test, mode="blank"))
    conds, perm, PP, *_ = P12.all_conditions(P, te, C["gen_test"])
    for c, le in conds.items():
        if os.path.exists(path(f"ri_{c}")): continue
        t = time.time(); save(f"ri_{c}", score(m, list(le), le, PP if c in perm else None))
        print(f"{tag} {c:16s} n={len(le)} {time.time()-t:.0f}s", flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()
