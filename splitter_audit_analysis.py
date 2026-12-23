"""Second-rater splitter audit (PLAN_v5 section 7). Corrected key: the index of the sentence the splitter actually removed,
found from the end (battery.blind_audit_sheet looked up the FIRST identical sentence; see PLAN_v5 deviation 1).
   python3 splitter_audit_analysis.py --problems problems.json --splits pid_splits.json --gen_base preds.json --rated rater_audit/splitter_audit_rated_rater1.csv"""
import argparse, collections, csv, json, os
import mmcot_mismatch as M, rationale_interventions as RI

def kappa(pairs):
    n = len(pairs); po = sum(a == b for a, b in pairs) / n
    ca, cb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    pe = sum(ca[l] * cb[l] for l in set(ca) | set(cb)) / n ** 2
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")

def main():
    ap = argparse.ArgumentParser()
    for k in ("problems", "splits", "gen_base", "rated"): ap.add_argument("--" + k)
    a = ap.parse_args()
    P = json.load(open(a.problems)); te = json.load(open(a.splits))["test"]; gen = dict(zip(te, json.load(open(a.gen_base))["preds"]))
    rows = list(csv.DictReader(open(a.rated))); out = {"items": len(rows)}
    pairs, multi, sent = [], [], []
    for r in rows:
        q = r["qid"]; ss = RI.sentences(M.strip_solution_prefix(gen[q])); E, C, _ = RI.split_mmcot(P, q, gen[q])
        kept = RI.sentences(E) if E else []
        # removed sentence = the position j such that ss without j equals the kept list (search from the end)
        j = next(i for i in range(len(ss) - 1, -1, -1) if ss[i] == C and ss[:i] + ss[i + 1:] == kept) + 1
        v = int(r["rater_commitment_sentence_number_or_0"]); pairs.append((v, j))
        if len(ss) > 1: multi.append((v, j))
        sent += [(int(i + 1 == v), int(i + 1 == j)) for i in range(len(ss))]
    for name, pr in (("all items", pairs), ("multi-sentence items", multi), ("sentence-level (binary)", sent)):
        po, k = kappa(pr); out[name] = {"n": len(pr), "agreement": po, "kappa": k}
        print(f"{name:26s} n={len(pr):4d}  agreement {100*po:.1f}%  Cohen's kappa {k:.3f}")
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "splitter_audit_results.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
