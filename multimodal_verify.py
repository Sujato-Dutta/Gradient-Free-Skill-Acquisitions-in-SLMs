"""Reload the archived overlays and verify the runnable multimodal study artifacts."""

from pathlib import Path

from inference import CPU_IDS, torch
from safetensors.torch import load_file

from autonomous_vision import pack_pixels
from multimodal_data import garment_cohorts
from multimodal_hosts import MODELS, OUT, StudyHost, generation_audit, read
from pilot import write
from replication_inventory import digest
from replication_study import task_metrics
from validation import verify_archive


def apply_overlay(host, path):
    tensors = load_file(path)
    keys = set(tensors)
    for i, block in host.blocks.items():
        prefix = f"suffix.{i}."
        subset = {key.removeprefix(prefix): tensors[key] for key in keys if key.startswith(prefix)}
        if not subset.keys() <= block.mlp.state_dict().keys():
            raise ValueError("Overlay contains a key outside the existing MLP tensors")
        block.mlp.load_state_dict(subset, strict=False)
    if any(not key.startswith(tuple(f"suffix.{i}." for i in host.blocks)) for key in keys):
        raise ValueError("Overlay targets a tensor outside the three compiled MLPs")
    host.verify_head()


def pack_from_layout(pixels, layout):
    coordinates = torch.tensor(layout["pixels"], dtype=torch.float64)
    marker = torch.tensor(layout["garment_marker"], dtype=torch.float64)
    source = pack_pixels(pixels, coordinates, marker).double()
    mapped = source @ torch.tensor(layout["map"], dtype=torch.float64).T
    if layout["homogeneous_axis"] is not None:
        homogeneous = torch.tensor(layout["homogeneous_axis"], dtype=torch.float64)
        mapped += layout["homogeneous_scale"] * mapped.norm(dim=-1, keepdim=True) * homogeneous
    return (layout["input_scale"] * mapped).float()


@torch.inference_mode()
def main():
    verify_archive()
    data = garment_cohorts()[2]["clean"]
    sample = torch.tensor([0, 15, 64, 79, 128, 143, 192, 207])
    targets = sample // 64
    verified = {}
    for name in MODELS:
        folder = OUT / name
        report = read(folder / "results.json")
        for arm in report["arms"].values():
            overlay = arm["overlay"]
            if digest(Path(overlay["path"])) != overlay["sha256"]:
                raise ValueError(f"Stored overlay digest mismatch for {name}")
        host = StudyHost(name)
        joint = report["arms"]["joint"]
        apply_overlay(host, Path(joint["overlay"]["path"]))
        layout = read(folder / "layout.json")
        metrics = task_metrics(host, pack_from_layout(data[sample], layout), targets, layout["vocab"]["apparel"])
        expected = joint["tasks"]["apparel"]["clean"]
        for mode in metrics:
            if metrics[mode]["per_item"] != [expected[mode]["per_item"][i] for i in sample.tolist()]:
                raise ValueError(f"Reloaded raster predictions differ for {name}")
        after = generation_audit(host.model, host.tokenizer)
        if after != joint["causal_generation"]:
            raise ValueError(f"Reloaded generation differs for {name}")
        verified[name] = {"overlays_sha256_checked": len(report["arms"]), "sample_ids": sample.tolist(),
                          "visual_agreement": True, "generation_agreement": True}
        print(name, "joint overlay reload verified", flush=True)
    write(OUT / "verification.json", {"cpu_ids": CPU_IDS, "models": verified})


if __name__ == "__main__":
    main()
