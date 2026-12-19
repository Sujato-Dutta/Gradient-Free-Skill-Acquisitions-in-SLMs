"""Pin and verify the four source checkpoints without running model inference."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

from inference import CPU_IDS, torch
from transformers import AutoConfig, AutoModelForCausalLM
from pilot import write


ASSETS = Path("assets/replication")
OUTPUT = Path("results/replication")
MODELS = {
    "pythia": ("EleutherAI/pythia-14m", "cf967c0a9a04383db6f7b1108d86b2962634b4ac", Path("assets/model")),
    "babyllama": ("babylm/babyllama-10m-2024", "073b4258651a7a6268fc48e708cdbad6a20bddab", ASSETS / "babyllama"),
    "datadecide": ("allenai/DataDecide-dclm-baseline-60M", "f30ef35183f9d6bdbd1401c582b24f25723c7235", ASSETS / "datadecide"),
    "gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e", ASSETS / "gpt2"),
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def tensor_header(path, remote_bytes=None):
    with path.open("rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        if length > 10_000_000:
            raise ValueError(f"Unexpected safetensors header size in {path}")
        tensors = json.loads(handle.read(length))
    tensors.pop("__metadata__", None)
    size = max(t["data_offsets"][1] for t in tensors.values())
    total = path.stat().st_size if remote_bytes is None else remote_bytes
    if total != 8 + length + size:
        raise ValueError(f"Incomplete tensor file {path}")
    return tensors


def inspect(name, remote_header=False):
    repo, revision, folder = MODELS[name]
    path = folder / "model.safetensors"
    expected = None
    if name != "pythia":
        tree = json.loads((ASSETS / f"{name}-tree.json").read_text(encoding="utf-8"))
        expected = next(row for row in tree if row["path"] == "model.safetensors")
    if remote_header and expected is not None:
        serialized = tensor_header(ASSETS / f"{name}-range.tmp", expected["size"])
        checksum = expected["lfs"]["oid"]
    else:
        serialized = tensor_header(path)
        checksum = digest(path)
        if expected is not None and checksum != expected["lfs"]["oid"]:
            raise ValueError(f"Stored weights differ from the published SHA-256 for {name}")
    if name == "datadecide":
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        width, layers, vocabulary = (config[key] for key in ("d_model", "n_layers", "embedding_size"))
        inner = width * config["mlp_ratio"] // 2
        prefix = "model.transformer."
        expected = {prefix + "wte.weight": [vocabulary, width], prefix + "ln_f.weight": [width],
                    prefix + "ff_out.weight": [vocabulary, width]}
        for i in range(layers):
            block = prefix + f"blocks.{i}."
            expected.update({block + key: shape for key, shape in {
                "att_proj.weight": [3 * width, width], "attn_out.weight": [width, width],
                "attn_norm.weight": [width], "ff_norm.weight": [width],
                "ff_proj.weight": [2 * inner, width], "ff_out.weight": [width, inner],
            }.items()})
        if {key: item["shape"] for key, item in serialized.items()} != expected:
            raise ValueError("DataDecide does not match the official fused tensor layout")
        aliases = {key: [(key, tuple(shape))] for key, shape in expected.items()}
    else:
        native_config = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(native_config, trust_remote_code=False)
            model.tie_weights()
        aliases = {}
        for label, param in model.named_parameters(remove_duplicate=False):
            aliases.setdefault(id(param), []).append((label, tuple(param.shape)))
        width, layers = native_config.hidden_size, native_config.num_hidden_layers
        config = native_config.to_dict()
    def storage(key):
        return key.removeprefix("transformer.") if name == "gpt2" else key
    shapes = {}
    for group in aliases.values():
        found = [key for key, shape in group if storage(key) in serialized and tuple(serialized[storage(key)]["shape"]) == shape]
        if not found:
            raise ArithmeticError(f"{name} has no stored parameter corresponding to {group}")
        shapes[group[0][0]] = list(group[0][1])
    all_param_keys = {storage(key) for group in aliases.values() for key, _ in group}
    buffers = {key: val["shape"] for key, val in serialized.items() if key not in all_param_keys}
    return {"repo": repo, "revision": revision, "folder": folder.as_posix(), "model_type": config["model_type"],
            "checkpoint_sha256": checksum, "config_sha256": digest(folder / "config.json"),
            "tokenizer_sha256": digest(folder / "tokenizer.json"),
            "parameters": sum(math.prod(shape) for shape in shapes.values()),
            "stored_tensor_scalars": sum(math.prod(t["shape"]) for t in serialized.values()),
            "other_serialized_tensors": buffers, "tied_parameters": [[key for key, _ in group] for group in aliases.values() if len(group) > 1],
            "width": width, "layers": layers, "config": config}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headers-only", action="store_true")
    args = parser.parse_args()
    inventory = {}
    for name in MODELS:
        result = inspect(name, args.headers_only)
        inventory[name] = result
        print(name, result["parameters"], result["model_type"], result["width"], result["layers"], flush=True)
    if len(inventory) != 4:
        raise ValueError("All four source checkpoint counts must be verified together")
    artifact = "header_inventory.json" if args.headers_only else "inventory.json"
    write(OUTPUT / artifact, {"cpu_ids": CPU_IDS, "full_bytes_verified": not args.headers_only, "checkpoints": inventory})


if __name__ == "__main__":
    main()
