"""PLAN_v11 Part B: builds the blind human audit of natural conflicts (no GPU).

Natural conflict (as in doubts_audit_checks.py): an F question whose ORIGINAL generated rationale commits (C) to a
wrong option. Target items: the 'evidence->gold' group (the answer model reading the evidence alone picks gold):
46 base + 36 large. Controls: an equal number per model, drawn at random (seed 11) from the 'evidence->committed' group
(the evidence alone picks C's wrong option), so the rater cannot assume every item supports one particular option.
The rater sees question, context, options and the evidence E only (C removed). No model outputs, no model size,
no group. Rows are shuffled (seed 11).
   python3 build_nc_audit.py --problems problems.json --splits pid_splits.json --gen_base BASE.json --gen_large LARGE.json
Writes rater_audit/nc_audit_blind.csv and results/nc_audit_KEY_do_not_show_rater.json."""
import argparse, csv, json, os, random
import numpy as np
import mmcot_mismatch as M, rationale_interventions as RI

HERE = os.path.dirname(os.path.abspath(__file__))
LETTERS = "ABCDE"


def main():
    ap = argparse.ArgumentParser()
    for k in ("problems", "splits", "gen_base", "gen_large"): ap.add_argument("--" + k)
    a = ap.parse_args()
    P = json.load(open(a.problems)); te = json.load(open(a.splits))["test"]
    am = lambda d, q: int(np.argmax(d[q]))
    rng = random.Random(11); rows, key = [], {}
    for size, gpath in (("base", a.gen_base), ("large", a.gen_large)):
        gen = dict(zip(te, json.load(open(gpath))["preds"])); eng = RI.build(P, te, gen, "mmcot", seed=0)
        L = lambda c: json.load(open(os.path.join(HERE, f"results_ri_{size}", "out", f"ri_{size}_{c}.json")))
        orig, eo, K = L("ORIG"), L("E_ONLY"), eng["target"]["ORIG"]
        nat = [q for q in eng["F"] if K[q] != P[q]["answer"]]
        target = [q for q in nat if am(eo, q) == P[q]["answer"]]
        pool = [q for q in nat if am(eo, q) == K[q]]
        control = rng.sample(pool, min(len(target), len(pool)))
        print(f"{size}: natural conflicts {len(nat)}, evidence->gold {len(target)}, controls {len(control)} of {len(pool)}")
        for grp, qs in (("evidence->gold", target), ("control evidence->committed", control)):
            for q in qs:
                E = M.strip_solution_prefix(eng["cond"]["E_ONLY"][q]).strip()
                rows.append((size, grp, q, E))
                key_id = f"{size}:{q}"
                key[key_id] = {"size": size, "group": grp, "qid": q, "gold": P[q]["answer"], "committed": K[q],
                               "orig_pick": am(orig, q), "evidence_only_pick": am(eo, q), "n_options": len(P[q]["choices"])}
    rng.shuffle(rows)
    os.makedirs(os.path.join(HERE, "rater_audit"), exist_ok=True)
    with open(os.path.join(HERE, "rater_audit", "nc_audit_blind.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "question", "context", "options", "evidence", "supported_option", "note"])
        for i, (size, grp, q, E) in enumerate(rows, 1):
            p = P[q]; key[f"{size}:{q}"]["item"] = i
            opts = "  ".join(f"({LETTERS[j]}) {c}" for j, c in enumerate(p["choices"]))
            w.writerow([i, p["question"], p["hint"] or "", opts, E or "(no evidence: the explanation had only one sentence)", "", ""])
    json.dump({"items": {v["item"]: v for v in key.values()}, "n": len(rows)},
              open(os.path.join(HERE, "results", "nc_audit_KEY_do_not_show_rater.json"), "w"), indent=1)
    print("wrote rater_audit/nc_audit_blind.csv", len(rows), "rows, and the key")


if __name__ == "__main__":
    main()
