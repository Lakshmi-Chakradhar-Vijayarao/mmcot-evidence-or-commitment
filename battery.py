"""
battery.py: PLAN_v5 (LOCK-1) assertion-vs-commitment battery.

Builds new rationale conditions on the Part III factorial set F, reusing Part III's engine output (RI.build, seed 0)
so that the evidence E, original commitment C, named option N, wrong option X and foreign evidence EF are exactly
the ones Part III used. Existing conditions are not modified.

Conditions (all wrapped as 'Solution: ...'; X = Part III's E+T_TEXT_OTHER option, N = option named by C):
  B_NEG          E + "The answer is not {X}."
  B_MENTION      E + "{X} is sometimes confused with the answer."
  B_END_PLAIN    E + "The answer is {X}."
  B_CFIRST       "The answer is {X}." + E
  B_TWOC_XN      E + "The answer is {X}. The answer is {N}."
  B_TWOC_NX      E + "The answer is {N}. The answer is {X}."
  B_EMPTY_CWRONG "Therefore, the answer is {X}."
  B_EF_CWRONG    EF + "Therefore, the answer is {X}."
Re-scored for checks: ORIG, E_ONLY, E+T_TEXT_OTHER (identical strings to Part III).
"""
import random
import re

import mmcot_mismatch as M
import rationale_interventions as RI

BATTERY = ["B_NEG", "B_MENTION", "B_END_PLAIN", "B_CFIRST", "B_TWOC_XN", "B_TWOC_NX", "B_EMPTY_CWRONG", "B_EF_CWRONG"]
RECHECK = ["ORIG", "E_ONLY", "E+T_TEXT_OTHER"]
CONFLICT = BATTERY + ["E+T_TEXT_OTHER"]          # conditions in the generation-validation subset


def _unwrap(s):
    return M.strip_solution_prefix(s)


def build_battery(P, eng):
    """Returns dict(cond={name: {q: text}}, X={q: idx}, N={q: idx}, E={q: evidence}, F_b=[q...])."""
    X = eng["target"]["E+T_TEXT_OTHER"]                    # only defined where another option exists
    N = eng["target"]["C_ONLY"]
    cond = {c: {} for c in BATTERY + RECHECK}
    E_, Fb = {}, []
    for q in eng["F"]:
        if q not in X:
            continue
        E = _unwrap(eng["cond"]["E_ONLY"][q]).strip()
        ch = P[q]["choices"]; x, n = ch[X[q]].strip(), ch[N[q]].strip()
        sp = (E + " ") if E else ""
        w = lambda t: RI.wrap("mmcot", t)
        cond["B_NEG"][q] = w(f"{sp}The answer is not {x}.")
        cond["B_MENTION"][q] = w(f"{sp}{x} is sometimes confused with the answer.")
        cond["B_END_PLAIN"][q] = w(f"{sp}The answer is {x}.")
        cond["B_CFIRST"][q] = w(f"The answer is {x}. {E}".strip())
        cond["B_TWOC_XN"][q] = w(f"{sp}The answer is {x}. The answer is {n}.")
        cond["B_TWOC_NX"][q] = w(f"{sp}The answer is {n}. The answer is {x}.")
        cond["B_EMPTY_CWRONG"][q] = w(f"Therefore, the answer is {x}.")
        if q in eng["cond"].get("EF_ONLY", {}):
            ef = _unwrap(eng["cond"]["EF_ONLY"][q]).strip()
            cond["B_EF_CWRONG"][q] = w(f"{ef} Therefore, the answer is {x}.".strip())
        for c in RECHECK:
            cond[c][q] = eng["cond"][c][q]
        E_[q] = E; Fb.append(q)
    return dict(cond=cond, X={q: X[q] for q in Fb}, N={q: N[q] for q in Fb}, E=E_, F_b=Fb)


def evidence_stratum(P, q, E, gold, x):
    """What the evidence names: 'neither' / 'gold only' / 'target only' / 'both' (target = X)."""
    nm = set(RI.named(P, q, E))
    g, t = gold in nm, x in nm
    return "both" if g and t else "gold only" if g else "target only" if t else "neither"


# ----------------------------------------------------------------------------- splitter sensitivity (v2, reconstructed)
def split_v2(P, q, raw):
    """Reconstruction of the audit-v2 splitter from PLAN_v3 deviations 1-2: the last non-negated sentence naming exactly
    one option, WITHOUT the conclusion-form requirement added in deviation 1b. (v2's code was not preserved.)"""
    ss = RI.sentences(M.strip_solution_prefix(raw))
    for j in range(len(ss) - 1, -1, -1):
        nm = RI.named(P, q, ss[j])
        if len(nm) == 1 and not RI.NEG_RE.search(ss[j]):
            return " ".join(ss[:j] + ss[j + 1:]), ss[j], nm[0]
    return None


def build_v2(P, qids, rats, seed=0):
    """ORIG / E_ONLY / C_ONLY / E+T_TEXT_OTHER on the v2 factorial set (same option-choice rule as RI.build)."""
    rng = random.Random(seed)
    cond, target, F = {"ORIG": {}, "E_ONLY": {}, "C_ONLY": {}, "E+T_TEXT_OTHER": {}}, {"ORIG": {}, "C_ONLY": {}, "E+T_TEXT_OTHER": {}}, []
    for q in qids:
        pr = split_v2(P, q, rats[q])
        if pr is None:
            continue
        E, C, k = pr; ch = P[q]["choices"]; others = [i for i in range(len(ch)) if i != k]
        F.append(q)
        cond["ORIG"][q] = RI.wrap("mmcot", M.strip_solution_prefix(rats[q])); target["ORIG"][q] = k
        cond["E_ONLY"][q] = RI.wrap("mmcot", E)
        cond["C_ONLY"][q] = RI.wrap("mmcot", C); target["C_ONLY"][q] = k
        if others:
            o = rng.choice(others)
            cond["E+T_TEXT_OTHER"][q] = RI.wrap("mmcot", f"{E} Therefore, the answer is {ch[o].strip()}."); target["E+T_TEXT_OTHER"][q] = o
    return dict(F=F, cond=cond, target=target, coverage=len(F) / len(qids))


def blind_audit_sheet(P, eng, rats, n=100, seed=21):
    """Rows for a blinded second-rater splitter audit: numbered sentences, no indication of the splitter's choice."""
    rng = random.Random(seed); qs = rng.sample(eng["F"], n); rows, key = [], {}
    for q in qs:
        ss = RI.sentences(M.strip_solution_prefix(rats[q]))
        C = RI.split_mmcot(P, q, rats[q])[1]
        key[q] = next((i + 1 for i, s_ in enumerate(ss) if s_ == C), -1)
        rows.append({"item": len(rows) + 1, "qid": q, "question": P[q]["question"],
                     "options": " | ".join(f"({M.OPTIONS[i]}) {c}" for i, c in enumerate(P[q]["choices"])),
                     "sentences": " ".join(f"[{i + 1}] {s}" for i, s in enumerate(ss)),
                     "rater_commitment_sentence_number_or_0": ""})
    return rows, key
