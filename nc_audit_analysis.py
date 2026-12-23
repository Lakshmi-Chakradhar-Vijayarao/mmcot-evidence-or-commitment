"""PLAN_v11 Part B analysis (frozen before any rating). Reads the rated sheet and the key.
   python3 nc_audit_analysis.py rater_audit/nc_audit_rated_rater1.csv   -> results/nc_audit_results.json
Rater label per item: an option letter (the evidence supports that option), N (supports no option / insufficient),
or M (supports more than one / ambiguous)."""
import csv, json, os, sys
from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__))
LETTERS = "ABCDE"


def cp(k, n):
    """Clopper-Pearson 95% interval, in %."""
    if n == 0: return [None, None]
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return [100 * float(lo), 100 * float(hi)]


def main():
    rated = {int(r["item"]): r["supported_option"].strip().upper() for r in csv.DictReader(open(sys.argv[1]))}
    key = json.load(open(os.path.join(HERE, "results", "nc_audit_KEY_do_not_show_rater.json")))["items"]
    miss = [i for i in map(int, key) if rated.get(i, "") == ""]
    assert not miss, f"unrated items: {miss[:10]}"
    R = {}
    for size in ("base", "large", "both"):
        for grp in ("evidence->gold", "control evidence->committed"):
            it = [v for v in key.values() if v["group"] == grp and (size == "both" or v["size"] == size)]
            lab = [rated[v["item"]] for v in it]
            hum_gold = [v for v, l in zip(it, lab) if l in LETTERS and LETTERS.index(l) == v["gold"]]
            hum_comm = [v for v, l in zip(it, lab) if l in LETTERS and LETTERS.index(l) == v["committed"]]
            fol = sum(v["orig_pick"] == v["committed"] for v in hum_gold)
            R[f"{size} | {grp}"] = {
                "n": len(it),
                "human: evidence supports gold": len(hum_gold),
                "human: evidence supports the committed (wrong) option": len(hum_comm),
                "human: no option / ambiguous": sum(l in ("N", "M") for l in lab),
                "human: another option": len(it) - len(hum_gold) - len(hum_comm) - sum(l in ("N", "M") for l in lab),
                "PRIMARY follow C | human says evidence supports gold": {"k": fol, "n": len(hum_gold),
                    "rate": 100 * fol / len(hum_gold) if hum_gold else None, "ci_cp": cp(fol, len(hum_gold))}}
    t = R["both | evidence->gold"]["PRIMARY follow C | human says evidence supports gold"]
    if t["n"] >= 20 and t["rate"] >= 80:
        lab = "natural-conflict claim holds on human-verified items"
    elif t["n"] < 20:
        lab = "too few human-verified items: natural-conflict claim restricted to 'wrong commitments occur and are followed'"
    else:
        lab = "verified items are followed less often: natural-conflict claim weakened"
    R["label"] = lab
    for k, v in R.items(): print(k, v)
    json.dump(R, open(os.path.join(HERE, "results", "nc_audit_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
