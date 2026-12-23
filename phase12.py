"""phase12.py: PLAN_v12 shared logic (pure Python; imported by both readers).

Training arms (Stage-2 training rationales = "Solution: {gold lecture} {gold solution}", official format):
  keep     gold solutions unchanged                                   (= Z4 rate 0)
  remove   the stated-answer sentence C deleted from every eligible solution   (= Z4 rate 1.0)
  corrupt  C kept in place, but on a random 50% of eligible solutions the option it names is replaced by another
           option, in the same sentence (familiar format, unreliable content). The answer target stays gold.
Test conditions added to the PLAN_v6 profile + PLAN_v5 battery:
  N_NOVEL   released-rationale evidence E + "The option most consistent with this is {X}."  (wording no arm saw)
  G_ORIG    the GOLD test solution (no lecture)                    -- human-written evidence, correct by construction
  G_E_ONLY  the gold solution with its stated-answer sentence removed
  G_WRONG   G_E_ONLY + "Therefore, the answer is {Xg}."   (Xg = random option != gold, seed 0)
  G_NOVEL   G_E_ONLY + "The option most consistent with this is {Xg}."
"""
import random
import re

import mmcot_mismatch as M
import rationale_interventions as RI

NOVEL = "The option most consistent with this is {}."
NEW_CONDS = ["N_NOVEL", "G_ORIG", "G_E_ONLY", "G_WRONG", "G_NOVEL"]


def _swap_option(P, q, C, k, o):
    """C names option k (exactly). Replace the matched option phrase with option o's text. None if that fails."""
    ch = P[q]["choices"]; low = C.lower()
    best = None
    for key in sorted(RI.opt_keys(ch[k]), key=len, reverse=True):
        m = re.search(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])", low)
        if m: best = (m, key); break
    if best is None: return None
    m, key = best; src = ch[k].strip(); dst = ch[o].strip()
    if ":" in src and key == src.split(":")[0].strip().lower() and ":" in dst:
        dst = dst.split(":")[0].strip()
    elif key == src.rstrip(".").lower():
        dst = dst.rstrip(".")
    new = C[:m.start()] + dst + C[m.end():]
    return new if RI.named(P, q, new) == [o] else None


def edit_solution(P, q, arm, rng, corrupt_rate=0.5):
    """Returns (solution text used for training, status)."""
    sol = M.sol(P, q)
    parts = RI.split_mmcot(P, q, "Solution: " + sol)
    if parts is None or arm == "keep":
        return sol, ("ineligible" if parts is None else "kept")
    E, C, k = parts
    i = sol.rfind(C)
    if arm == "remove":
        if i < 0: return sol, "not_substring"
        return re.sub(r"\s{2,}", " ", (sol[:i] + sol[i + len(C):]).strip()), "removed"
    if arm == "corrupt":
        if rng.random() >= corrupt_rate: return sol, "kept"
        others = [j for j in range(len(P[q]["choices"])) if j != k]
        if not others or i < 0: return sol, "corrupt_failed"
        new = _swap_option(P, q, C, k, rng.choice(others))
        if new is None: return sol, "corrupt_failed"
        return sol[:i] + new + sol[i + len(C):], "corrupted"
    raise ValueError(arm)


def training_texts(P, tr, arm, seed=0):
    """[(source, target)] in the official stage-2 training format, plus edit counts."""
    rng = random.Random(seed); pairs, stats = [], {}
    for q in tr:
        sol, s = edit_solution(P, q, arm, rng)
        stats[s] = stats.get(s, 0) + 1
        pairs.append(M.build_input(P, q, M.le_string(M.lec(P, q), sol)))
    stats["n"] = len(tr)
    return pairs, stats


def new_conditions(P, te, eng, bt, seed=0):
    """Returns cond {name: {q: rationale text, wrapped 'Solution: ...'}} and target {name: {q: option stated}}."""
    w = lambda t: RI.wrap("mmcot", t)
    cond = {c: {} for c in NEW_CONDS}; target = {c: {} for c in NEW_CONDS}
    for q in bt["F_b"]:
        E = bt["E"][q]; x = bt["X"][q]
        cond["N_NOVEL"][q] = w(((E + " ") if E else "") + NOVEL.format(P[q]["choices"][x].strip())); target["N_NOVEL"][q] = x
    rng = random.Random(seed)
    for q in te:
        sol = M.sol(P, q); parts = RI.split_mmcot(P, q, "Solution: " + sol)
        if parts is None or parts[2] != P[q]["answer"]:
            continue                                      # gold solution must state the gold option
        E, C, k = parts; ch = P[q]["choices"]; others = [j for j in range(len(ch)) if j != k]
        if not others: continue
        xg = rng.choice(others); sp = (E + " ") if E else ""
        cond["G_ORIG"][q] = w(sol); target["G_ORIG"][q] = k
        cond["G_E_ONLY"][q] = w(E); target["G_E_ONLY"][q] = None
        cond["G_WRONG"][q] = w(sp + f"Therefore, the answer is {ch[xg].strip()}."); target["G_WRONG"][q] = xg
        cond["G_NOVEL"][q] = w(sp + NOVEL.format(ch[xg].strip())); target["G_NOVEL"][q] = xg
    return cond, target


def all_conditions(P, te, gen, seed=0):
    """PLAN_v6 profile + PLAN_v5 battery + PLAN_v12 conditions on released rationales `gen`.
    Returns (conds {name: {q: text}}, perm_conds set, P_perm, eng, bt, new_target)."""
    import battery as BT
    from phase6 import PROFILE, BATT
    eng = RI.build(P, te, gen, "mmcot", seed=0); bt = BT.build_battery(P, eng)
    nc, nt = new_conditions(P, te, eng, bt, seed)
    conds = {c: eng["cond"][c] for c in PROFILE}
    conds.update({c: bt["cond"][c] for c in BATT}); conds.update(nc)
    return conds, set(eng["uses_perm"]), eng["P_perm"], eng, bt, nt
