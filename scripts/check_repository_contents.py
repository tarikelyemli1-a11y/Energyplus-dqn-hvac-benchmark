
"""
Check repository completeness for R8 reproducibility.
"""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]

folders = ["data", "results", "figures", "notebooks", "src", "docs", "scripts"]

print("Repository completeness check\n")

for folder in folders:
    path = ROOT / folder
    files = [f for f in path.rglob("*") if f.is_file()] if path.exists() else []
    print(f"{folder}: {len(files)} file(s)")
    for f in files[:10]:
        print("  -", f.relative_to(ROOT))
    if len(files) > 10:
        print("  ...")

manifest = []

for f in ROOT.rglob("*"):
    if f.is_file() and ".git" not in str(f):
        manifest.append({
            "file": str(f.relative_to(ROOT)),
            "size_bytes": f.stat().st_size,
        })

(ROOT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

print("\nMANIFEST.json updated.")
print("Total files:", len(manifest))
