"""Validate every file listed in MANIFEST.json without modifying the repository."""

from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MANIFEST.json"


def listed_paths(manifest: dict):
    for key in (
        "data",
        "results_tables",
        "action_distribution_outputs",
        "main_figures",
        "scripts",
        "source_code",
    ):
        for relative in manifest.get(key, []):
            yield key, relative


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    missing = []
    print("Repository manifest check\n")
    for category, relative in listed_paths(manifest):
        path = ROOT / relative
        state = "PASS" if path.is_file() else "MISSING"
        print(f"[{state}] {category}: {relative}")
        if not path.is_file():
            missing.append(relative)

    if missing:
        raise SystemExit(f"\nManifest check failed: {len(missing)} missing file(s).")
    print("\nAll manifest-listed files are present.")


if __name__ == "__main__":
    main()
