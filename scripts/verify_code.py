"""Check that leap/ in this repository matches the code archive used for all runs (leap_code.zip v3).
Usage: python3 scripts/verify_code.py
The only expected difference is LEAP_Framework_Specification.md, where a personal e-mail address and internal
planning notes were removed before publication (documentation only; no code)."""
import hashlib, json, os, sys
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "leap")
man = json.load(open(os.path.join(root, "CODE_ARCHIVE_MANIFEST.json")))
print("archive:", man["archive"], man["archive_sha256"])
bad = []
for name, sha in sorted(man["files"].items()):
    local = os.path.join(root, "README_code.md" if name == "README.md" else name)
    ok = os.path.exists(local) and hashlib.sha256(open(local, "rb").read()).hexdigest() == sha
    print(("OK  " if ok else "DIFF"), name)
    if not ok: bad.append(name)
expected = {"LEAP_Framework_Specification.md"}
sys.exit(0 if set(bad) <= expected else 1)
