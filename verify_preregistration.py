"""Checks every file hashed in the pre-registrations (docs/preregistration/PLAN_v*.md) against its recorded
SHA-256 prefix. Exit code 1 on any mismatch.   python3 verify_preregistration.py"""
import glob, hashlib, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
bad = ok = sup = 0
for plan in sorted(glob.glob(os.path.join(HERE, "docs", "preregistration", "PLAN_v*.md"))):
    rows = re.findall(r"`([\w.+-]+\.(?:py|ipynb|csv|md))`\s*\|\s*`([0-9a-f]{16})`", open(plan).read())
    last = {}
    for name, h in rows: last[name] = h          # same rule as the launcher: the last hash listed in a plan is the current one
    for name, h in last.items():
        hits = [os.path.join(HERE, name)] if os.path.exists(os.path.join(HERE, name)) else glob.glob(os.path.join(HERE, "**", name), recursive=True)
        got = hashlib.sha256(open(hits[0], "rb").read()).hexdigest()[:16] if hits else "MISSING"
        if got == h: ok += 1
        else: bad += 1; print(f"MISMATCH {os.path.basename(plan)}: {name} expected {h} (last listed) got {got}")
    sup += len(rows) - len(last)
print(f"{ok} frozen files verified, {bad} mismatched, {sup} earlier hashes superseded by later amendments in the same plan")
sys.exit(1 if bad else 0)
