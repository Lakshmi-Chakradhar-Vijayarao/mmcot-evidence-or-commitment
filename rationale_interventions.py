"""
rationale_interventions.py: PLAN_v3 intervention engine (evidence vs commitment vs ignored).

For each test question, builds controlled rationale variants and records, per condition, which option the variant's
commitment states (the "target"), so analysis can compute accuracy, follow-rate and letter anchoring.
Works for MM-CoT rationales ("Solution: ...") and for VLM rationales ending in "Therefore, the answer is (X).".
"""
import copy
import random
import re

import numpy as np

import mmcot_mismatch as M

OPT = M.OPTIONS


# ----------------------------------------------------------------------------- splitting
def opt_keys(opt):
    o = opt.strip()
    ks = {o, o.rstrip(".")}
    if ":" in o:
        ks.add(o.split(":")[0].strip())
    return [k.lower() for k in ks if k]


def named(P, q, text):
    t = text.lower()
    return [i for i, c in enumerate(P[q]["choices"])
            if any(re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", t) for k in opt_keys(c))]


def sentences(t):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\\n|(?<=[.!?])n(?=[A-Z])", t) if s.strip()]


NEG_RE = re.compile(r"\b(not|never|no|cannot|isn't|aren't|doesn't|don't|won't|wasn't|weren't)\b|n't\b", re.I)


def split_mmcot(P, q, raw):
    """(evidence, commitment, named_index): commitment = the LAST sentence that names exactly one option and is not
    negated (audit v1 showed negated sentences name the option being ruled out); evidence = all other sentences, in
    order. None if no such sentence exists. (PLAN_v3 deviation 1: rule revised after the 100-example audit failed.)"""
    ss = sentences(M.strip_solution_prefix(raw))
    for j in range(len(ss) - 1, -1, -1):
        nm = named(P, q, ss[j])
        if len(nm) == 1 and not NEG_RE.search(ss[j]) and CONCL_RE.search(ss[j]):
            return " ".join(ss[:j] + ss[j + 1:]), ss[j], nm[0]
    return None


# Deviation 1b (audit v2 failed at ~86%): a commitment must read as a conclusion: a generic conclusion marker, or one of
# ScienceQA's identification templates. Descriptions of each option and definitions are excluded.
CONCL_RE = re.compile(
    r"^(so|therefore|thus|hence|because)\b|answer is|this illustrates|\bis (an?|the) (acquired|inherited)|"
    r"^(this|the) (country|continent|state|colony|ocean|force|sentence|text|word|source)\b.* (is|uses|describes)\b|"
    r"is the capital of|is farthest|in common is|the better estimate|^it is an? |is a run-on sentence|"
    r"suggests that|is in (past|present|future) tense|\bmust be\b|has (a|the) more (negative|positive) connotation",
    re.I)


LETTER_RE = re.compile(r"answer is \(?([A-E])\)?")


def split_vlm(P, q, text):
    """VLM rationale: commitment = the sentence containing 'the answer is'; named index from its letter."""
    m = list(LETTER_RE.finditer(text))
    if not m:
        return None
    idx = OPT.index(m[-1].group(1))
    if idx >= len(P[q]["choices"]):
        return None
    start = text.rfind(".", 0, m[-1].start()) + 1
    return text[:start].strip(), text[start:].strip(), idx


# ----------------------------------------------------------------------------- permutation
def rotate(P, qids):
    """Copy of P with every multi-option question's choices rotated by one (a derangement): new[i] = old[(i+1) % n].
    Returns (P_perm, old_to_new) where old_to_new[q][j] is the new index of old option j."""
    Pp = {q: dict(P[q]) for q in P}
    o2n = {}
    for q in qids:
        ch = P[q]["choices"]; n = len(ch)
        if n < 2:
            o2n[q] = list(range(n)); continue
        Pp[q] = dict(P[q]); Pp[q]["choices"] = [ch[(i + 1) % n] for i in range(n)]
        o2n[q] = [(j - 1) % n for j in range(n)]
        Pp[q]["answer"] = o2n[q][P[q]["answer"]]
    return Pp, o2n


# ----------------------------------------------------------------------------- conditions
def wrap(system, text):
    """MM-CoT expects 'Solution: ...'; the VLM gets the bare text (its prompt adds the cue)."""
    return ("Solution: " + text).strip() if system == "mmcot" else text.strip()


def build(P, qids, rats, system="mmcot", seed=0):
    """
    rats: {q: rationale string} (MM-CoT raw stage-1 output, or VLM generated text).
    Returns dict with:
      F            list of factorial questions (commitment found)
      cond[name]   {q: rationale string}   (only questions where the condition is defined)
      target[name] {q: option index stated by the condition's commitment (in the P that condition uses)}
      uses_perm    set of condition names scored with the rotated problems
      P_perm, o2n  rotated problems and index map
    """
    rng = random.Random(seed)
    sp = split_mmcot if system == "mmcot" else split_vlm
    parts = {q: sp(P, q, rats[q]) for q in qids}
    F = [q for q in qids if parts[q] is not None]
    P_perm, o2n = rotate(P, qids)
    cond, target = {}, {}

    def put(name, q, text, tgt):
        cond.setdefault(name, {})[q] = wrap(system, text)
        target.setdefault(name, {})[q] = tgt

    by_cat = {}
    for q in F:
        by_cat.setdefault(P[q]["category"], []).append(q)
    for q in F:
        E, C, k = parts[q]
        ch = P[q]["choices"]; n = len(ch)
        others = [i for i in range(n) if i != k]
        o = rng.choice(others) if others else k
        put("ORIG", q, rats[q] if system == "vlm" else M.strip_solution_prefix(rats[q]), k)
        put("E_ONLY", q, E, None)
        put("C_ONLY", q, C, k)
        if others:
            sw = C
            for key in sorted(opt_keys(ch[k]), key=len, reverse=True):
                sw = re.sub(r"(?i)(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])", ch[o].strip(), sw)
            if system == "vlm":
                sw = LETTER_RE.sub(lambda m_: f"answer is ({OPT[o]})", sw)
            put("E+C_SWAP", q, (E + " " + sw).strip(), o)
            put("E+T_TEXT_OTHER", q, f"{E} Therefore, the answer is {ch[o].strip()}.", o)
            put("E+T_LETTER_OTHER", q, f"{E} Therefore, the answer is ({OPT[o]}).", o)
        put("E+T_TEXT", q, f"{E} Therefore, the answer is {ch[k].strip()}.", k)
        put("E+T_HENCE", q, f"{E} Hence, {ch[k].strip()}.", k)
        put("E+T_CHOICE", q, f"{E} So the correct choice is {ch[k].strip()}.", k)
        put("E+T_LETTER", q, f"{E} Therefore, the answer is ({OPT[k]}).", k)
        pool = [x for x in by_cat[P[q]["category"]] if x != q]
        if pool:
            f = rng.choice(pool); Ef = parts[f][0]
            put("EF+C", q, (Ef + " " + C).strip(), k)
            put("EF_ONLY", q, Ef, None)
        # permutation: same rationale, options rotated; target = new position of the named option text
        if n > 1:
            put("PERM", q, rats[q] if system == "vlm" else M.strip_solution_prefix(rats[q]), o2n[q][k])
            put("PERM+T_LETTER", q, f"{E} Therefore, the answer is ({OPT[k]}).", k)   # stated letter (now a different option)
    # imported whole rationales, over all questions
    cats = {}
    for q in qids:
        cats.setdefault(P[q]["category"], []).append(q)
    for q in qids:
        same = [x for x in cats[P[q]["category"]] if x != q]
        diff = [x for x in qids if P[x]["category"] != P[q]["category"]]
        if same:
            f = rng.choice(same); put("FOREIGN_SAME", q, rats[f] if system == "vlm" else M.strip_solution_prefix(rats[f]), None)
        f = rng.choice(diff); put("FOREIGN_DIFF", q, rats[f] if system == "vlm" else M.strip_solution_prefix(rats[f]), None)
    return dict(F=F, cond=cond, target=target, uses_perm={"PERM", "PERM+T_LETTER"}, P_perm=P_perm, o2n=o2n,
                coverage=len(F) / len(qids))


# ----------------------------------------------------------------------------- analysis
def profile(P, qids, probs, eng, n_boot=10000, seed=0):
    """probs: {cond: {q: [p over options]}}. Returns per-condition metrics and the PLAN_v3 profile with CIs."""
    rng = np.random.default_rng(seed)
    Pp, o2n = eng["P_perm"], eng["o2n"]
    res = {}
    def gold(c, q): return (Pp if c in eng["uses_perm"] else P)[q]["answer"]
    for c, pr in probs.items():
        qs = [q for q in pr if q in eng["cond"].get(c, pr)]
        am = {q: int(np.argmax(pr[q])) for q in qs}
        acc = np.array([am[q] == gold(c, q) for q in qs])
        r = {"n": len(qs), "acc": 100 * acc.mean()}
        tg = eng["target"].get(c, {})
        fq = [q for q in qs if tg.get(q) is not None]
        if fq:
            r["follow"] = 100 * float(np.mean([am[q] == tg[q] for q in fq]))
        if c == "PERM+T_LETTER":
            r["chooses_stated_letter"] = r.pop("follow", None)
            r["chooses_original_option_text"] = 100 * float(np.mean([am[q] == o2n[q][tg[q]] for q in fq]))
        if c != "ORIG" and "ORIG" in probs and c not in eng["uses_perm"]:
            kl = [float(np.sum(np.array(probs["ORIG"][q]) * (np.log(np.array(probs["ORIG"][q]) + 1e-12) - np.log(np.array(pr[q]) + 1e-12))))
                  for q in qs if q in probs["ORIG"]]
            r["kl_from_orig"] = float(np.mean(kl)) if kl else None
        res[c] = r

    def paired(c1, c2, metric="acc"):
        qs = [q for q in probs[c1] if q in probs.get(c2, {})]
        a = np.array([int(np.argmax(probs[c1][q])) == gold(c1, q) for q in qs], float)
        b = np.array([int(np.argmax(probs[c2][q])) == gold(c2, q) for q in qs], float)
        d = b - a; idx = rng.integers(0, len(d), (n_boot, len(d))); bt = d[idx].mean(1) * 100
        mc = M.mcnemar_exact(a.astype(bool), b.astype(bool))
        return {"n": len(qs), "delta": 100 * d.mean(), "ci": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))], "p": mc["p"]}

    def follow_ci(c):
        tg = eng["target"][c]; qs = [q for q in probs[c] if tg.get(q) is not None]
        f = np.array([int(np.argmax(probs[c][q])) == tg[q] for q in qs], float)
        idx = rng.integers(0, len(f), (n_boot, len(f))); bt = f[idx].mean(1) * 100
        return {"n": len(qs), "value": 100 * f.mean(), "ci": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]}

    prof = {}
    if "E_ONLY" in probs:
        prof["U_E"] = paired("ORIG", "E_ONLY")
    if "E+T_TEXT_OTHER" in probs:
        prof["S_C"] = follow_ci("E+T_TEXT_OTHER")
        prof["CR"] = paired("ORIG", "E+T_TEXT_OTHER")
        prof["CR"]["acc_conflict"] = res["E+T_TEXT_OTHER"]["acc"]
    if "FOREIGN_DIFF" in probs:
        prof["I_R"] = paired("ORIG", "FOREIGN_DIFF")
        # PLAN_v3 defines I_R = Acc(ORIG) - Acc(FOREIGN_DIFF); paired() returns cond - ORIG, so flip the sign
        prof["I_R"]["delta"] = -prof["I_R"]["delta"]; prof["I_R"]["ci"] = [-prof["I_R"]["ci"][1], -prof["I_R"]["ci"][0]]
    if "NONE" in probs:
        prof["I_R_none"] = paired("ORIG", "NONE")
        prof["I_R_none"]["delta"] = -prof["I_R_none"]["delta"]; prof["I_R_none"]["ci"] = [-prof["I_R_none"]["ci"][1], -prof["I_R_none"]["ci"][0]]
    pv = {k: v["p"] for k, v in prof.items() if isinstance(v, dict) and "p" in v}
    prof["holm"] = M.holm(pv) if pv else {}
    # regime rules (PLAN_v3)
    sc = prof.get("S_C", {}).get("value"); ue = prof.get("U_E", {}).get("delta")
    ir = prof.get("I_R", {}).get("delta"); irn = prof.get("I_R_none", {}).get("delta")
    regime = "mixed"
    if sc is not None and sc >= 50:
        regime = "commitment"
    elif sc is not None and sc < 20 and ir is not None and abs(ir) < 5 and (irn is None or abs(irn) < 5):
        regime = "ignored"
    elif sc is not None and sc < 50 and ue is not None and ue >= -10:
        regime = "evidence"
    prof["regime"] = regime
    return res, prof
