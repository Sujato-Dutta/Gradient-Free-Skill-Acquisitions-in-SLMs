"""Verify and freeze the primary multimodal checkpoints and their input layouts."""

import hashlib
import json
from pathlib import Path


ROOT = Path("results/multimodal")
MANIFEST = ROOT / "frozen_checkpoints.json"
SUCCESSFUL = ("pythia", "tinystories", "babyllama")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(manifest):
    for entry in manifest["files"].values():
        path = Path(entry["path"])
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Frozen file changed: {path}")
        if path.stat().st_mode & 0o222:
            raise ValueError(f"Missing read-only flag on {path}")
    inventory = read(ROOT / "inventory.json")["models"]
    for host, entry in manifest["sources"].items():
        if entry["sha256"] != inventory[host]["sha256"] or entry["parameters"] != inventory[host]["parameters"]:
            raise ValueError(f"Frozen source identity differs for {host}")


def freeze():
    if MANIFEST.exists():
        result = read(MANIFEST)
        verify(result)
        return result
    inventory = read(ROOT / "inventory.json")["models"]
    verified = read(ROOT / "verification.json")["models"]
    result = {"files": {}, "sources": {host: {key: inventory[host][key] for key in ("repo", "sha256", "parameters")}
                                       for host in inventory},
              "visual_coexistence": list(SUCCESSFUL), "confirmed_text_retention": ["tinystories", "babyllama"]}

    def add(key, path, expected=None):
        value = digest(path)
        if expected is not None and value != expected:
            raise ValueError(f"Stored overlay changed: {path}")
        result["files"][key] = {"path": path.as_posix(), "sha256": value, "bytes": path.stat().st_size}

    for host in inventory:
        folder = ROOT / host
        arms = read(folder / "results.json")["arms"]
        if not verified[host]["visual_agreement"] or len(arms) != verified[host]["overlays_sha256_checked"]:
            raise ValueError(f"Missing replay verification for {host}")
        add(f"{host}/layout", folder / "layout.json")
        for arm, data in arms.items():
            overlay = data["overlay"]
            add(f"{host}/{arm}", Path(overlay["path"]), overlay["sha256"])
    centered = read(ROOT / "gptbert/centered_lowering.json")
    if not centered["reload_verified"]:
        raise ValueError("Centered GPT-BERT replay verification missing")
    overlay = centered["overlay"]
    add("gptbert/centered_joint", Path(overlay["path"]), overlay["sha256"])

    for entry in result["files"].values():
        Path(entry["path"]).chmod(0o444)
    MANIFEST.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    MANIFEST.chmod(0o444)
    verify(result)
    return result


if __name__ == "__main__":
    manifest = freeze()
    print(f"Verified and froze {len(manifest['files']) - len(manifest['sources'])} overlays and {len(manifest['sources'])} layouts")
