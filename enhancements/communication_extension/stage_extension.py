"""Package the frozen extension in a separate workspace for Slurm."""

import argparse
import ast
import hashlib
from io import BytesIO
import json
from pathlib import Path, PureWindowsPath
import tarfile


HERE = Path("enhancements/communication_extension")
PRIOR = Path("enhancements/gpu_campaign")


def source_closure(entry):
    pending, seen = list(entry), set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        code = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(code):
            names = ()
            if isinstance(node, ast.Import):
                names = (alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = (node.module,)
            for name in names:
                file = name.split(".")[0] + ".py"
                for folder in (HERE, PRIOR, Path(".")):
                    item = folder / file
                    if item.is_file():
                        pending.append(item)
                        break
    return seen


def stage(output, panel):
    locked = json.loads((HERE / "audit_mnist_gate_replay.json").read_bytes())
    files = set()
    for name in locked["hashes"]:
        archive_path = PureWindowsPath(name)
        if archive_path.is_absolute():
            if archive_path.name not in {"protocol.json", "prompt_catalog.json"} or archive_path.parent.name != HERE.name:
                raise ValueError(f"Unexpected absolute manifest path: {name}")
            files.add(HERE / archive_path.name)
        else:
            files.add(Path(name))
    files.update(source_closure(HERE / name for name in ("e1_bottleneck.py", "e2_multihead.py", "e3_accessibility.py", "e5_mixed.py")))
    files.update(HERE / name for name in ("cpu_extension.sbatch", "locked_inputs.json", "locked_inputs.sha256",
                                         "audit_mnist_gate_replay.json", "audit_mnist_gate_replay.sha256",
                                         "protocol.sha256", "e2_development_design.json", "e2_development_design.sha256"))
    files.update(PRIOR.glob("*protocol.json"))
    files.update((PRIOR / "runs/3712433").glob("*.json"))
    files.update((PRIOR / "runs/3712913").glob("*d2*.json"))
    files.update((PRIOR / "runs/3712923").glob("*d2*.json"))
    files.update((PRIOR / "runs/3713437").glob("*.json"))
    files.update((PRIOR / "runs/3714771").glob("*.json"))
    files.update(Path(name) for name in (
        "assets/replication/arr_followup/circuit_basis.pt",
        "assets/replication/babyllama-tree.json", "results/replication/inventory.json",
        "results/multimodal/babyllama/layout.json", "results/multimodal/tinystories/layout.json",
    ))
    mapping = {p.as_posix(): p for p in files} | {
        (PRIOR / "placement_inputs.pt").as_posix(): panel,
        "sitecustomize.py": PRIOR / "ls6_sitecustomize.py",
    }
    sums = []
    with tarfile.open(output, "x:gz") as archive:
        for name, source in sorted(mapping.items()):
            if Path(name).is_absolute() or PureWindowsPath(name).drive or ".." in Path(name).parts:
                raise ValueError(f"Expected a portable workspace-relative archive path: {name}")
            data = source.read_bytes()
            sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
            item = tarfile.TarInfo(name)
            item.size = len(data)
            archive.addfile(item, BytesIO(data))
        data = "".join(sums).encode("ascii")
        item = tarfile.TarInfo("staged.sha256")
        item.size = len(data)
        archive.addfile(item, BytesIO(data))
    print(f"Prepared {len(mapping)} checked files, {output.stat().st_size:,} bytes.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("placement_panel", type=Path)
    args = cli.parse_args()
    stage(args.archive, args.placement_panel)
