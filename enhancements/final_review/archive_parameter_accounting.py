"""Count changed scalars in the original four serialized joint overlays."""

from hashlib import sha256
import json
from pathlib import Path

from safetensors.torch import load_file
import torch


ROOT = Path(__file__).resolve().parents[2]
LAYERS = {
    "tinystories": ("assets/replication/tinystories/pytorch_model.bin", "transformer.h", "mlp.c_fc.weight", True),
    "babyllama": ("assets/replication/babyllama/model.safetensors", "model.layers", "mlp.gate_proj.weight", True),
    "pythia": ("assets/model/model.safetensors", "gpt_neox.layers", "mlp.dense_h_to_4h.weight", True),
    "gptbert": ("assets/replication/gptbert/pytorch_model.bin", "model.mlp_layers", "mlp.1.weight", False),
}


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def account(name, setup, inventory):
    base_file, prefix, input_name, has_mlp_prefix = setup
    base = ROOT / base_file
    if digest(base) != inventory["sha256"]:
        raise ValueError(f"Base digest mismatch for {name}")
    native = load_file(base) if base.suffix == ".safetensors" else torch.load(base, weights_only=True, map_location="cpu")
    source_indices = sorted(int(k.split(".")[len(prefix.split("."))]) for k in native if (
        k.startswith(prefix + ".") and k.endswith("." + input_name)
    ))
    folder = ROOT / "results/multimodal" / name
    record = read(folder / "joint.json")
    overlay_path = folder / "joint_overlay.safetensors"
    if digest(overlay_path) != record["overlay"]["sha256"]:
        raise ValueError(f"Overlay digest mismatch for {name}")
    overlay = load_file(overlay_path)
    result = {"host_parameters": inventory["parameters"], "overlay_sha256": digest(overlay_path), "layers": {}}
    for layer in ("4", "5"):
        prefix_key = f"{prefix}.{source_indices[int(layer)-6]}."
        stock = {k.removeprefix(prefix_key): v for k, v in native.items() if k.startswith(prefix_key)}
        edit = {k.removeprefix(f"suffix.{layer}."): v for k, v in overlay.items() if k.startswith(f"suffix.{layer}.")}
        input_key = input_name.removeprefix("mlp.") if has_mlp_prefix else input_name
        prep = {key: stock[f"mlp.{key}" if has_mlp_prefix else key].to(v.dtype) for key, v in edit.items()}
        reads = (edit[input_key] != prep[input_key]).any(dim=1)
        if name == "gptbert":
            upper, lower = reads.chunk(2)
            slots = upper | lower
        else:
            slots = reads
        if int(slots.sum()) != record["slots"][layer]:
            raise ValueError(f"The archived logical rewrite cannot be identified in {name} layer {layer}")
        details = {}
        for key, new in edit.items():
            original = prep[key]
            changed = new != original
            k = key.split(".")
            is_read = k[0] in ("gate_proj", "up_proj", "c_fc", "dense_h_to_4h") or (
                name == "gptbert" and k[1] == "1"
            )
            if is_read:
                mask = slots.repeat(2) if name == "gptbert" else slots
                compiled, compensated = changed[mask].sum(), changed[~mask].sum()
            elif new.ndim == 2:
                compiled, compensated = changed[:, slots].sum(), changed[:, ~slots].sum()
            else:
                compiled, compensated = 0, changed.sum()
            details[key] = {"compiled_changed": int(compiled), "compensation_changed": int(compensated),
                            "frobenius_delta": float((new.double()-original.double()).norm())}
        result["layers"][layer] = {"logical_slots": int(slots.sum()), "tensors": details}
    for category in ("compiled_changed", "compensation_changed"):
        result[category] = sum(v[category] for layer in result["layers"].values() for v in layer["tensors"].values())
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    inventory = read(ROOT / "results/multimodal/inventory.json")["models"]
    results = {name: account(name, setup, inventory[name]) for name, setup in LAYERS.items()}
    with Path(__file__).with_name("p0_parameter_accounting.json").open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
