"""Trace where the registered Qwen raster carrier diverges from the compiled circuit."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from inference import torch

from cpu_frozen_followup import require_cpu, write
from cpu_placement import prepare, source_programs
from multimodal_study import trace
from replication_core import sentence_batches
from replication_inventory import digest
from replication_study import active_apply, fit_bindings
from stage_a import QwenHost, sample
from visual_pilot import load_digits


@contextmanager
def replace_residual(layer, raster):
    def patch(_module, args):
        return (raster.expand_as(args[0]).clone(), *args[1:])

    handle = layer.register_forward_pre_hook(patch)
    try:
        yield
    finally:
        handle.remove()


def inspect(host, raster, block, slots, labels, packed, truth):
    observed = {}

    def store(name):
        def hook(_module, args):
            observed[name] = args[0][:, 0].double().clone()
        return hook

    handles = [block.norm.register_forward_pre_hook(store("before_norm")),
               block.entry.register_forward_pre_hook(store("after_norm")),
               block.out.register_forward_pre_hook(store("slots"))]
    try:
        hidden = host.forward(inputs_embeds=raster)
    finally:
        for handle in handles:
            handle.remove()
    selected = observed["slots"][:, slots]
    read = observed["after_norm"] @ block.reads[slots].double().T
    mapping = torch.nn.functional.one_hot(labels, 10).double()
    votes = selected @ mapping
    cosines = torch.nn.functional.cosine_similarity(observed["before_norm"], packed[:, 0].double())
    return {
        "predictions": host.head(hidden[:, 0]).argmax(1).tolist(),
        "vote_class": votes.argmax(1).tolist(),
        "vote_accuracy": float((votes.argmax(1) == truth).double().mean()),
        "residual_cosine_to_packed_median": float(cosines.median()),
        "residual_norm_median": float(observed["before_norm"].norm(dim=1).median()),
        "gate_preactivation_median": float(read.median()),
        "gate_preactivation_max_median": float(read.max(dim=1).values.median()),
        "positive_gate_fraction": float((read > 0).double().mean()),
        "prototype_activation_abs_max_by_image": selected.abs().max(dim=1).values.tolist(),
    }


@torch.inference_mode()
def run(args):
    require_cpu()
    load = lambda path: json.loads(path.read_bytes())
    protocol, receipt, pilot = (load(path) for path in (args.protocol, args.checkpoint, args.pilot))
    if pilot["passed"] or pilot["checks"].get("local_digit") or "placement" not in pilot:
        raise ValueError("Only diagnose the registered missing local recognizer")
    if pilot["protocol_sha256"] != digest(args.protocol):
        raise ValueError("Stage A protocol changed")
    snapshot = Path(receipt["snapshot"])
    if digest(snapshot / "model.safetensors") != protocol["weights_sha256"]:
        raise ValueError("Checkpoint source changed")
    host = QwenHost(snapshot, protocol, receipt)
    panel = torch.load(args.panel, map_location="cpu", weights_only=True)
    if digest(args.panel) != pilot["inputs"]["panel_sha256"]:
        raise ValueError("Calibration panel changed")
    train, train_labels = load_digits("optdigits.tra")
    test, test_labels = load_digits("optdigits.tes")
    rng = torch.Generator().manual_seed(protocol["seed"])
    bank = sample(train_labels, 4, rng).tolist()
    if bank != pilot["inputs"]["prototype"]:
        raise ValueError("Prototype split did not replay")
    examples = pilot["inputs"]["heldout"]
    labels = train_labels[bank]
    truth = test_labels[examples]
    source = source_programs()
    calibration = trace(host, sentence_batches(host, panel["calibration"][:48], batch=8))
    vocab = pilot["placement"]["vocab"]
    port, image, axis, recovery, grouping, programs, guards = prepare(
        host, source, calibration, vocab, panel, (3, 4)
    )
    _, digit = source.vision.programs(train[bank], labels, source.spec)
    digit["writes"] = axis[:, labels].T * source.spec["gain"]
    fits, bindings, _, _ = fit_bindings(
        host, port, programs | {"digit": {4: digit}}, grouping, calibration, guards, recovery
    )
    for layer in fits:
        if fits[layer][0].tolist() != pilot["placement"]["slots"][str(layer)]:
            raise ValueError("The placement slots did not replay")
    active_apply(recovery, fits, bindings)
    slots = fits[4][0][:len(bank)]
    raster = image(test[examples], source.vision.mode)
    block = host.blocks[4]
    block_index = host.layer_indices[4]
    panels = {}
    for name, patch_layer in (("unmodified_route", None), ("restore_before_geometry", block_index - 1),
                              ("restore_before_prototypes", block_index)):
        pieces = []
        for i, portion in enumerate(raster.split(12)):
            subset = truth[i * 12:i * 12 + len(portion)]
            if patch_layer is None:
                result = inspect(host, portion, block, slots, labels, portion, subset)
            else:
                with replace_residual(host.base.layers[patch_layer], portion):
                    result = inspect(host, portion, block, slots, labels, portion, subset)
            pieces.append(result)
        votes = [item for row in pieces for item in row["vote_class"]]
        top = [item for row in pieces for item in row["predictions"]]
        targets = torch.tensor(vocab["digit"])[truth]
        panels[name] = {"chunks": pieces, "accuracy": float((torch.tensor(top) == targets).double().mean()),
                        "vote_accuracy": float((torch.tensor(votes) == truth).double().mean())}
    if panels["unmodified_route"]["vote_accuracy"] != pilot["placement"]["prototype_accuracy"]:
        raise ValueError("Unmodified diagnostic arm did not reproduce the Stage A prototype score")
    host.verify_head()
    write(args.output, {"probe": panels, "scope": "Diagnostic residual replacement", "pilot_sha256": digest(args.pilot)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "checkpoint", "pilot", "panel", "output"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
