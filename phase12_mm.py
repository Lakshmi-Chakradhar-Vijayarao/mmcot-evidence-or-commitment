"""phase12_mm.py: PLAN_v12 job for the MM-CoT reader (FLAN-Alpaca-base + fusion, ViT features; transformers 4.30).
Recipe identical to PLAN_v9 (10 epochs, lr 5e-5, batch 8, best of {2,...,10} on validation with the released generated
rationales). Arms from phase12.training_texts. Saves the best weights (fp16) and scores test + every condition."""
import gc, json, os, time
import numpy as np
import mmcot_mismatch as M
import mmcot_sprint as SP
import phase12 as P12
from phase6 import wrap, _acc


def run(arm, seed, C, OUT, epochs=10, bs=8, lr=5e-5, init="declare-lab/flan-alpaca-base", eval_every=2,
        device="cuda", score_bs=32):
    import torch
    P, tr, va, te = C["P"], C["tr"], C["va"], C["te"]
    tag = f"p12mm_{arm}_s{seed}"
    path = lambda n, ext="json": os.path.join(OUT, f"{tag}_{n}.{ext}")
    save = lambda n, o: json.dump(o, open(path(n), "w"))
    img = lambda qs: M.image_getter(qs, C["feats"], C["name_map"], "real")
    score = lambda m, qs, le, PP=None: SP.option_probs(m, tok, PP or P, qs, le, img(qs), bs=score_bs, device=device)
    pairs, stats = P12.training_texts(P, tr, arm, seed); save("train_stats", stats); print(tag, stats, flush=True)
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
    conds, perm, PP, *_ = P12.all_conditions(P, te, C["gen_test"])
    for c, le in conds.items():
        if os.path.exists(path(f"ri_{c}")): continue
        t = time.time(); save(f"ri_{c}", score(m, list(le), le, PP if c in perm else None))
        print(f"{tag} {c:16s} n={len(le)} {time.time()-t:.0f}s", flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()
