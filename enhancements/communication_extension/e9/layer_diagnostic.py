"""Measure the registered raster carrier and prototype computation across depth."""

import argparse
import json
from pathlib import Path

from inference import torch
from autonomous_vision import pack_pixels

from cpu_frozen_followup import require_cpu, write
from cpu_placement import prepare, source_programs
from multimodal_study import GARMENTS, trace
from replication_core import sentence_batches
from replication_inventory import digest
from replication_study import active_apply, fit_bindings
from stage_a import QwenHost, sample
from visual_pilot import load_digits


def describe(x):
    x = x.double().reshape(-1)
    if not x.numel():
        raise ValueError("The diagnostic distribution is empty")
    points = torch.quantile(x, x.new_tensor([.05, .5, .95]))
    return {"mean": float(x.mean()), "p05": float(points[0]), "median": float(points[1]),
            "p95": float(points[2]), "observations": x.numel()}


def raster_statistics(hidden, port, reference, vision, prototypes, labels, gold, spec):
    decoded = hidden @ port.map / port.scale
    pixel_axes = vision.pixels.double()
    decoded_pixels = decoded @ pixel_axes
    target_pixels = reference @ pixel_axes
    denominator = target_pixels.norm(dim=1).clamp_min(1e-12)
    error = (decoded_pixels - target_pixels).norm(dim=1) / denominator
    fitted_scale = ((decoded_pixels * target_pixels).sum(1) /
                    decoded_pixels.square().sum(1).clamp_min(1e-12)).clamp_min(0)
    scale_free_error = (decoded_pixels * fitted_scale[:, None] - target_pixels).norm(dim=1) / denominator
    marker = decoded @ vision.mode
    reference_marker = reference @ vision.mode
    projected_marker = port.map @ vision.mode
    marker_cos = torch.nn.functional.cosine_similarity(hidden, projected_marker[None], dim=1)

    def features(pixels):
        low = pixels @ vision.literal.double().T
        strength = spec["strength"]
        if strength:
            edge = (pixels @ vision.haar.double().T).abs()
            low = torch.cat((low, strength * edge), dim=1)
        return torch.nn.functional.normalize(low, dim=1, eps=1e-12)

    similarities = features(decoded_pixels) @ prototypes.T
    matching = gold[:, None] == labels
    own = similarities.masked_fill(~matching, -torch.inf).amax(1)
    other = similarities.masked_fill(matching, -torch.inf).amax(1)
    return {
        "relative_pixel_reconstruction_error": describe(error),
        "scale_aligned_pixel_reconstruction_error": describe(scale_free_error),
        "carrier_marker_gain": describe(marker / reference_marker),
        "marker_direction_cosine": describe(marker_cos),
        "decoded_prototype_similarity": describe(similarities),
        "decoded_top_correct_class_similarity": describe(own),
        "decoded_top_wrong_class_similarity": describe(other),
        "decoded_correct_class_margin": describe(own - other),
        "decoded_nearest_prototype_accuracy": float((labels[similarities.argmax(1)] == gold).double().mean()),
        "residual_norm": describe(hidden.norm(dim=1)),
    }


def circuit_statistics(hidden, compiled, norm, class_labels, truth):
    """Evaluate the same compiled prototype read on each recorded residual."""
    read, _, writes, multiplier = compiled
    normalized = norm(hidden.float()).double()
    preactivation = normalized @ read.T
    activated = torch.nn.functional.silu(preactivation) * (normalized @ multiplier.T)
    write = activated @ writes.T
    votes = activated @ torch.nn.functional.one_hot(class_labels, 10).double()
    residual_size = hidden.norm(dim=1).clamp_min(1e-12)
    return {
        "positive_prototype_channel_fraction": describe((preactivation > 0).double().mean(1)),
        "prototype_top_preactivation": describe(preactivation.amax(1)),
        "prototype_absolute_amplitude": describe(activated.abs().amax(1)),
        "hypothetical_write_norm": describe(write.norm(dim=1)),
        "hypothetical_write_to_residual_norm": describe(write.norm(dim=1) / residual_size),
        "hypothetical_vote_accuracy": float((votes.argmax(1) == truth).double().mean()),
    }


def collect(host, raster, edited_slots):
    states = [[] for _ in host.base.layers]
    output = {i: [] for i in edited_slots}

    def residual(i):
        def collect_residual(_module, args):
            states[i].append(args[0][:, 0].double().clone())
        return collect_residual

    def circuit(layer_id, indices):
        block = host.blocks[layer_id]
        def collect_output(_module, args):
            activations = args[0][:, 0, indices].double()
            output[layer_id].append(activations @ block.writes[:, indices].double().T)
        return collect_output

    handles = [block.post_attention_layernorm.register_forward_pre_hook(residual(i))
               for i, block in enumerate(host.base.layers)]
    handles.extend(host.blocks[i].out.register_forward_pre_hook(circuit(i, indices))
                   for i, indices in edited_slots.items())
    try:
        for portion in raster.split(12):
            host.forward(inputs_embeds=portion)
    finally:
        for handle in handles:
            handle.remove()
    return [torch.cat(x) for x in states], {i: torch.cat(x) for i, x in output.items()}


@torch.inference_mode()
def run(args):
    require_cpu()
    protocol = json.loads(args.protocol.read_bytes())
    receipt = json.loads(args.checkpoint.read_bytes())
    snapshot = Path(receipt["snapshot"])
    if (receipt["revision"], digest(snapshot / "model.safetensors")) != (protocol["revision"], protocol["weights_sha256"]):
        raise ValueError("Checkpoint source changed")
    host = QwenHost(snapshot, protocol, receipt)
    panel = torch.load(args.panel, map_location="cpu", weights_only=True)
    stats = protocol["stage_a"]
    pixels, labels = load_digits("optdigits.tra")
    rng = torch.Generator().manual_seed(protocol["seed"])
    allowed = torch.ones(len(labels), dtype=torch.bool)
    bank = sample(labels, 4, rng, allowed)
    allowed[bank] = False
    fit = sample(labels, stats["construction_images_per_digit"], rng, allowed)
    allowed[fit] = False
    dev = sample(labels, stats["development_images_per_digit"], rng, allowed)
    gold = labels[dev]
    vocab = {"digit": [host.single((str(i),)) for i in range(10)],
             "apparel": [host.single(forms) for forms in GARMENTS.values()],
             "dot": [host.single(forms) for forms in ((" False", " false", "False", "false"),
                                                       (" True", " true", "True", "true"))]}
    source = source_programs()
    native = trace(host, sentence_batches(host, panel["calibration"][:48], batch=8))
    port, image, axis, recovery, grouping, programs, protected = prepare(
        host, source, native, vocab, panel, (3, 4)
    )
    teachers = labels[bank]
    _, digit = source.vision.programs(pixels[bank], teachers, source.spec)
    digit["writes"] = axis[:, teachers].T * source.spec["gain"]
    fits, bindings, gates, _ = fit_bindings(
        host, port, programs | {"digit": {4: digit}}, grouping, native, protected, recovery
    )
    active_apply(recovery, fits, bindings)
    slots = {3: fits[3][0][:len(programs["visual"][3]["rows"])], 4: fits[4][0][:len(bank)]}
    reference = pack_pixels(pixels[dev], source.vision.pixels, source.vision.mode)[:, 0].double()
    raster = image(pixels[dev], source.vision.mode)
    states, writes = collect(host, raster, slots)
    print(f"Captured {len(states)} layers on {len(dev)} development rasters.", flush=True)
    gallery = pixels[bank].double()
    low = gallery @ source.vision.literal.double().T
    if source.spec["strength"]:
        edge = (gallery @ source.vision.haar.double().T).abs()
        low = torch.cat((low, source.spec["strength"] * edge), dim=1)
    prototypes = torch.nn.functional.normalize(low, dim=1, eps=1e-12)
    rows = []
    for i, residual in enumerate(states):
        stats = raster_statistics(residual, port, reference, source.vision, prototypes, teachers, gold, source.spec)
        rows.append({"layer": i, **stats,
                     **circuit_statistics(residual, bindings[4][0], host.blocks[4].norm, teachers, gold)})
    for i, values in writes.items():
        row = rows[host.layer_indices[i]]
        magnitude = values.norm(dim=1)
        size = states[host.layer_indices[i]].norm(dim=1).clamp_min(1e-12)
        row["actual_registered_write_norm"] = describe(magnitude)
        row["actual_registered_write_to_residual_norm"] = describe(magnitude / size)
    host.verify_head()
    write(args.output, {
        "scope": "Development-only readout and fixed prototype score projection",
        "readpoint": "Residual at input to the post-attention RMSNorm in each native layer",
        "counterfactual": "The hypothetical read uses the same installed prototype rows and prototype-block RMSNorm at every site",
        "protocol_sha256": digest(args.protocol), "panel_sha256": digest(args.panel),
        "development_ids": dev.tolist(), "prototype_ids": bank.tolist(),
        "registered_layers": host.layer_indices, "gate_calibration": gates, "layers": rows,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "checkpoint", "panel", "output"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
