"""Bundle only the frozen inputs needed for the first Lonestar6 replay."""

import argparse
import ast
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tarfile

from multimodal_data import retention_data


HERE = Path("enhancements/gpu_campaign")


def python_inputs(entry):
    visited, pending = set(), [entry]
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        for statement in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))):
            if isinstance(statement, ast.ImportFrom) and statement.module:
                modules = (statement.module,)
            elif isinstance(statement, ast.Import):
                modules = tuple(alias.name for alias in statement.names)
            else:
                continue
            for module in modules:
                target = Path(f"{module.partition('.')[0]}.py")
                if target.is_file() and target not in visited:
                    pending.append(target)
    return visited


def assemble(output, defer_weights):
    inputs = python_inputs(HERE / "replay.py") | {
        HERE / "replay.sbatch", HERE / "stage_weights.sbatch", Path("acl_paper/repro/visual_readout_audit.json"),
        Path("assets/vision/optdigits.tra"), Path("assets/vision/optdigits.tes"),
        Path("assets/replication/babyllama-tree.json"), Path("enhancements/protocol.json"),
        Path("results/multimodal/frozen_checkpoints.json"), Path("results/replication/inventory.json"),
    }
    model_root = Path("assets/replication")
    models = {"babyllama": ("model.safetensors",), "tinystories": ("source.json", "tree.json", "pytorch_model.bin")}
    common_names = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                    "merges.txt", "vocab.json", "generation_config.json", "added_tokens.json")
    for name, model_names in models.items():
        inputs.update(model_root / name / filename for filename in model_names)
        inputs.update(p for filename in common_names if (p := model_root / name / filename).is_file())
        inputs.update(Path("results/multimodal") / name / file for file in ("layout.json", "joint_overlay.safetensors"))
    _, held, _ = retention_data()
    indexes = list(range(0, len(held), 10))
    text = (json.dumps({"source": "Frozen EWT development cohort", "indices": indexes,
                        "ewt_sentences": [held[i] for i in indexes]}, indent=2) + "\n").encode()
    entries = {p.as_posix(): p for p in sorted(inputs)}
    text_name = (HERE / "replay_text.json").as_posix()
    hashes = []
    for name, path in entries.items():
        with path.open("rb") as source:
            hashes.append(f"{hashlib.file_digest(source, 'sha256').hexdigest()}  {name}\n")
    hashes.append(f"{hashlib.sha256(text).hexdigest()}  {text_name}\n")
    with tarfile.open(output, "x", format=tarfile.PAX_FORMAT) as archive:
        for name, path in entries.items():
            if defer_weights and path.name in ("pytorch_model.bin", "model.safetensors"):
                continue
            archive.add(path, arcname=name)
        for name, body in ((text_name, text), ("input.sha256", "".join(hashes).encode("ascii"))):
            info = tarfile.TarInfo(name)
            info.size = len(body)
            archive.addfile(info, BytesIO(body))
    print(f"Prepared {len(entries)+2-(2 if defer_weights else 0)} members, {output.stat().st_size:,} bytes. "
          "No environment or credential files included.",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--defer-weights", action="store_true", help="Fetch the pinned base weights through Slurm")
    args = parser.parse_args()
    assemble(args.output, args.defer_weights)
