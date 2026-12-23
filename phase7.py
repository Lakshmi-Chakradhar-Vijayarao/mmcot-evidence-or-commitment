"""
phase7.py: PLAN_v7 (LOCK-5) job: K = 10 self-consistency for the released MM-CoT base pipeline.

1. Temperature selection on a fixed random 500-question validation subset (seed 0): for T in TEMPS, sample K = 10
   rationales with the released stage-1 model (decoder-cache patch applied), score every sample with the released
   answer model B, and compute the AURC of the pre-registered score pm (below). The T with the lowest validation AURC
   is used for test (ties -> the higher T).
2. Test: K = 10 samples at the chosen T for all 4,241 questions, each scored by B.
Scores (for B's greedy answer aB):  pm = mean over {greedy, K samples} of p(aB);  vote = share of samples with argmax = aB.
Saves sample texts' option probabilities and generated-token counts (for the cost comparison).
"""
import json
import os
import random
import time

import numpy as np

import mmcot_mismatch as M
import mmcot_sprint as SP

TEMPS = [0.5, 0.7, 1.0]
K = 10


def aurc(c, conf):
    o = np.argsort(-np.asarray(conf), kind="mergesort"); cc = np.asarray(c, float)[o]
    return float((1 - np.cumsum(cc) / np.arange(1, len(cc) + 1)).mean())


def scores(P, qids, greedy_pr, sample_prs):
    """greedy_pr: {q: probs}; sample_prs: list of K {q: probs}. Returns correctness of aB, pm, vote."""
    aB = {q: int(np.argmax(greedy_pr[q])) for q in qids}
    c = [aB[q] == P[q]["answer"] for q in qids]
    pm = [(greedy_pr[q][aB[q]] + sum(s[q][aB[q]] for s in sample_prs)) / (1 + len(sample_prs)) for q in qids]
    vote = [np.mean([int(np.argmax(s[q])) == aB[q] for s in sample_prs]) for q in qids]
    return c, pm, vote


def run(C, OUT, r1, ans, tok, device="cuda", bs=32, n_val=500):
    """C: dict(P, va, te, feats, name_map, gen_val, gen_test). r1 = stage-1 model, ans = answer model B."""
    P, va, te = C["P"], C["va"], C["te"]
    path = lambda n: os.path.join(OUT, f"sc_{n}.json")
    have = lambda n: os.path.exists(path(n))
    save = lambda n, o: json.dump(o, open(path(n), "w"))
    load = lambda n: json.load(open(path(n)))
    img = lambda qs: M.image_getter(qs, C["feats"], C["name_map"], "real")
    wrap = lambda r: ("Solution: " + M.strip_solution_prefix(r)).strip()
    SP.patch_kv_cache()

    def sample_and_score(qids, T, name):
        if have(name):
            return load(name)
        src = [SP.stage1_input(P, q)[0] for q in qids]
        t = time.time(); passes = SP.sample_passes(r1, tok, src, img(qids), K=K, temperature=T, seed=0, bs=bs, device=device)
        ntok = [[len(tok(p[i]).input_ids) for p in passes] for i in range(len(qids))]
        prs = [SP.option_probs(ans, tok, P, qids, {q: wrap(p[i]) for i, q in enumerate(qids)}, img(qids), bs=bs, device=device) for p in passes]
        out = {"T": T, "qids": qids, "probs": prs, "gen_tokens": {q: ntok[i] for i, q in enumerate(qids)}, "seconds": time.time() - t}
        save(name, out); print(f"{name}: {len(qids)} questions x {K} samples, {time.time()-t:.0f}s", flush=True)
        return out

    # greedy (released) rationales scored by B
    if not have("greedy_val"):
        save("greedy_val", SP.option_probs(ans, tok, P, va, {q: wrap(C["gen_val"][q]) for q in va}, img(va), bs=bs, device=device))
    if not have("greedy_test"):
        save("greedy_test", SP.option_probs(ans, tok, P, te, {q: wrap(C["gen_test"][q]) for q in te}, img(te), bs=bs, device=device))
    gv, gt = load("greedy_val"), load("greedy_test")

    # 1) temperature selection on validation
    sub = sorted(random.Random(0).sample(va, n_val), key=va.index)
    sel = {}
    for T in TEMPS:
        r = sample_and_score(sub, T, f"val_T{T}")
        c, pm, vote = scores(P, sub, gv, r["probs"])
        sel[T] = {"aurc_pm": aurc(c, pm), "aurc_vote": aurc(c, vote)}
        print(f"T={T}: val AURC pm {sel[T]['aurc_pm']:.4f}  vote {sel[T]['aurc_vote']:.4f}", flush=True)
    best = min(sel.values(), key=lambda v: v["aurc_pm"])["aurc_pm"]
    T_star = max(T for T in TEMPS if sel[T]["aurc_pm"] == best)
    save("temperature_selection", {"by_T": {str(k): v for k, v in sel.items()}, "T_star": T_star, "n_val": n_val})
    print("chosen T", T_star, flush=True)

    # 2) test at T*
    r = sample_and_score(te, T_star, "test")
    c, pm, vote = scores(P, te, gt, r["probs"])
    print(f"test AURC pm {aurc(c, pm):.4f}  vote {aurc(c, vote):.4f}", flush=True)
