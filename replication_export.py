"""Preserve the measured active configurations as verified weight overlays."""

from pathlib import Path

from inference import torch
from safetensors.torch import load_file, save_file

from pilot import write
from replication_core import Host, Port, Reconstruction, sentence_batches, trace
from replication_data import texts
from replication_inventory import MODELS, OUTPUT, digest, inspect
from replication_programs import Programs
from replication_study import active_apply, fit_bindings
from validation import read, verify_archive


def changed_tensors(host):
    return {f"suffix.{i}.{name}": tensor.contiguous() for i, block in host.blocks.items()
            for name, tensor in block.mlp.state_dict().items()
            if not torch.equal(tensor, host.initial[i][name])}


def same_tensors(left, right):
    return left.keys() == right.keys() and all(torch.equal(left[key], right[key]) for key in left)


def save_overlay(path, tensors):
    if path.exists():
        if not same_tensors(load_file(path), tensors):
            raise ValueError(f"Refusing to replace a different checkpoint at {path}")
    else:
        temporary = path.with_suffix(".staging")
        save_file(tensors, temporary)
        temporary.replace(path)
    return {"path": path.as_posix(), "sha256": digest(path), "changed_existing_tensors": len(tensors)}


def replay(host, port, grouping, programs, calibration, protected, recovery, measured):
    fit, bindings, gates, _ = fit_bindings(host, port, programs, grouping, calibration, protected, recovery)
    if {str(i): len(plan[0]) for i, plan in fit.items()} != measured["logical_slots"]:
        raise ValueError("Replayed slot counts differ from the measured arm")
    if gates != measured["gate_calibration"]:
        raise ValueError("Replayed gate calibration differs from the measured arm")
    host.reset()
    active_apply(recovery, fit, bindings)
    host.verify_head()
    return changed_tensors(host)


@torch.inference_mode()
def export(name):
    folder = OUTPUT / name
    manifest = folder / "overlay_manifest.json"
    if manifest.exists():
        result = read(manifest)
        for row in result["overlays"].values():
            if digest(Path(row["path"])) != row["sha256"]:
                raise ValueError("An archived overlay changed")
        return
    if name == "datadecide":
        from replication_olmo_local import narrow_utilities
        narrow_utilities()
    source = inspect(name)
    measured = read(folder / "results.json")["installations"]
    host = Host(name, source["parameters"])
    programs = Programs()
    train, _, _ = texts()
    calibration = trace(host, sentence_batches(host, train))
    port = Port(host, programs.basis, calibration)
    protected = {key: trace(host, None, packed) for key, packed in programs.protected(port).items()}
    recovery = {i: Reconstruction(host.blocks[i], row[0]) for i, row in calibration.items()}
    compiled = {}
    result = {"base_sha256": source["checkpoint_sha256"], "parameter_count": source["parameters"],
              "port_layout": (folder / "joint80_layout.json").as_posix(), "overlays": {}}

    for arm in ("joint80", "scope", "vision", "dot", "joint40", "joint160", "qa"):
        modes = ("scope", "vision", "dot") if arm.startswith("joint") else (arm,)
        size = int(arm.removeprefix("joint")) if arm.startswith("joint") else 80
        if size not in compiled:
            compiled[size] = programs.compile(host, port, size)[0]
        layers = compiled[size]
        grouping = {i: [mode for mode in modes if i in layers[mode]] for i in host.blocks}
        grouping = {i: group for i, group in grouping.items() if group}
        tensors = replay(host, port, grouping, layers, calibration, protected, recovery, measured[arm])
        path = folder / f"{arm}_overlay.safetensors"
        if arm == "joint80" and digest(path) != measured[arm]["archived_overlay"]["sha256"]:
            raise ValueError("The original joint overlay changed")
        result["overlays"][arm] = save_overlay(path, tensors)
    write(manifest, result)
    print(name, "verified measured overlays", len(result["overlays"]), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    verify_archive()
    for name in ([args.model] if args.model else MODELS):
        export(name)
