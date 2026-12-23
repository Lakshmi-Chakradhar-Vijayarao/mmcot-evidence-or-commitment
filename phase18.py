"""phase18.py: PLAN_v18, training wrong-share dose on M3CoT. phase17 is used unchanged (frozen hash 3017c2a8504d9e12).

Dose arm D<pct>: the out-of-fold training rationales (Rnat) with a random subset of the wrong-stated ones replaced by
their Rfix version (phase17.arm_rationales("Rfix"), i.e. fix_option, or removal where the edit fails). The subset is the
first k items of one fixed permutation (seed 18) of the wrong-stated questions, so the subsets are nested across doses
and identical across training seeds. k is the smallest value that brings the wrong share among rationales stating
exactly one option (phase17.stated; the PLAN_v15 / p17_gate G2 denominator) to or below the target."""
import numpy as np
import phase17 as PH

SEL_SEED = 18
TARGETS = {"D19": 0.19, "D38": 0.38}


def share(P, tr, rats):
    st = [(q, PH.stated(P, q, rats[q])) for q in tr]
    st = [(q, s) for q, s in st if s is not None]
    w = sum(s[2] != P[q]["answer"] for q, s in st)
    return w / len(st), w, len(st)


def dose_rationales(arm, P, tr, oof):
    """Returns (rats, stats) for arm in TARGETS."""
    target = TARGETS[arm]
    nat, _ = PH.arm_rationales("Rnat", P, tr, oof)
    fix, fst = PH.arm_rationales("Rfix", P, tr, oof)
    W = sorted(q for q in tr if (s := PH.stated(P, q, oof[q])) is not None and s[2] != P[q]["answer"])
    order = [W[i] for i in np.random.RandomState(SEL_SEED).permutation(len(W))]
    _, w0, n0 = share(P, tr, nat)
    # fixing one W item lowers w by 1; it lowers the stated count by 1 only if Rfix removed its commitment
    drop = {q: PH.stated(P, q, fix[q]) is None for q in W}
    w, n, k = w0, n0, 0
    while w / n > target:
        q = order[k]; w -= 1; n -= drop[q]; k += 1
    rats = dict(nat); rats.update({q: fix[q] for q in order[:k]})
    sh, ws, ns = share(P, tr, rats)
    assert (ws, ns) == (w, n), (ws, ns, w, n)
    return rats, {"arm": arm, "target": target, "n_wrong_stated_oof": len(W), "k_corrected": k,
                  "k_removed": int(sum(drop[q] for q in order[:k])), "wrong_stated": ws, "stated": ns, "wrong_share": sh,
                  "rfix_stats": fst}
