"""Inventory and verify the pre-existing research artifacts without writing to them."""

import argparse
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "enhancements/original_sha256.json"
EXCLUDED = {
    ".git", ".agents", ".codex", ".aws", ".venv", "__pycache__", "enhancements",
    "assets/replication/hub_runtime", "assets/replication/plot_runtime", "assets/replication/plot_config",
    "assets/replication/runtime", "assets/replication/olmo_deps", "assets/replication/xet-cache",
    "assets/replication/xet-gpt2", "tmp/pdfs/acl2027/chrome_profile", "tmp/pdfs/acl2027/chrome_profile_verified",
    "tmp/pdfs/acl2027/tex_cache", "tmp/pdfs/acl2027/engine", "tmp/pdfs/acl2027/mpl",
    "tmp/pdfs/acl2027/pdf_runtime", "tmp/pdfs/acl2027/render_runtime",
}


def inventory():
    paths = {}
    for directory, folders, files in os.walk(ROOT):
        base = Path(directory)
        folders[:] = [d for d in folders if d not in EXCLUDED and (base / d).relative_to(ROOT).as_posix() not in EXCLUDED]
        for filename in files:
            path = base / filename
            if path.is_file():
                paths[path.relative_to(ROOT).as_posix()] = path
    return paths


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "verify"))
    parser.add_argument("--final", action="store_true", help="Write a separate final verification receipt.")
    args = parser.parse_args()
    paths = inventory()
    if args.mode == "record":
        if MANIFEST.exists():
            raise FileExistsError(MANIFEST)
        records = {key: {"bytes": path.stat().st_size, "sha256": digest(path)} for key, path in sorted(paths.items())}
        with MANIFEST.open("x", encoding="utf-8") as handle:
            json.dump({"excluded_runtime_and_metadata_directories": sorted(EXCLUDED), "files": records}, handle, indent=2)
            handle.write("\n")
        print(f"Recorded {len(records)} original files ({sum(r['bytes'] for r in records.values()):,} bytes)")
    else:
        records = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
        changed = [key for key, rec in records.items() if key not in paths or paths[key].stat().st_size != rec["bytes"]
                   or digest(paths[key]) != rec["sha256"]]
        added = sorted(paths.keys() - records.keys())
        report = {"original_files": len(records), "changed_or_missing": changed, "added_outside_enhancements": added,
                  "manifest_sha256": digest(MANIFEST)}
        name = "final_preservation_verification.json" if args.final else "preservation_verification.json"
        with (MANIFEST.parent / name).open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
        print(json.dumps(report))
        if changed or added:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
