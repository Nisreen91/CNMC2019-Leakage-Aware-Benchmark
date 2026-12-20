"""Check leap/ against the code archive used for all runs (leap_code.zip v3; SHA-256 per file in
leap/CODE_ARCHIVE_MANIFEST.json). Usage: python3 scripts/verify_code.py
Expected differences, all non-computational: the default workspace path in src/leap/config.py, the documentation
in README.md (leap/README_code.md), and LEAP_Framework_Specification.md (personal contact details removed). For
config.py the check also confirms that the code is identical to the archive apart from that default path."""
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
# config.py: restoring the archive's default workspace path must reproduce the archived file exactly
cfg = open(os.path.join(root, "src", "leap", "config.py"), "rb").read().replace(
    b"/content/drive/MyDrive/LEAP_workspace", b"/content/drive/MyDrive/Scientific_Reports_Revision_2026")
cfg_ok = hashlib.sha256(cfg).hexdigest() == man["files"]["src/leap/config.py"]
print(("OK  " if cfg_ok else "DIFF"), "src/leap/config.py identical to the archive apart from the default workspace path")
expected = {"LEAP_Framework_Specification.md", "README.md", "src/leap/config.py"}
sys.exit(0 if set(bad) <= expected and cfg_ok else 1)
