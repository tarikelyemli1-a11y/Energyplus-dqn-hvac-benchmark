
"""
Rebuild ZIP archive of the repository folder.
"""

from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
ZIP_PATH = BASE / f"{ROOT.name}.zip"

if ZIP_PATH.exists():
    ZIP_PATH.unlink()

with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ROOT.rglob("*"):
        if f.is_file() and ".git" not in str(f):
            z.write(f, f.relative_to(BASE))

print("ZIP rebuilt:", ZIP_PATH)
