"""Causal and nonlinear-head diagnostics for the frozen GPT-BERT overlays."""

import math

from arr_followup import get_state, overlay, reference_indices
from inference import torch
from replication_data import image_sets
from replication_study import task_metrics

from data import images, read, write_once
from reviewer import OUT, report


def accuracy(host, logits, y, vocab):
    return {"n": len(y), "greedy": int((logits.argmax(1) == torch.tensor(vocab)[y]).sum()),
            "forced": int((logits[:, vocab].argmax(1) == y).sum())}


def raster_logits(host, packed):
    return torch.cat([host.head(host.forward(inputs_embeds=part)[:, -1]) for part in packed.split(24)])


def gate_trace(host, packed, selections):
    seen = {}
    for layer, selected in selections.items():
        block = host.blocks[layer]
        columns = block.writes[:, selected].double()
        captures = []

        def observe(_module, inputs):
            return captures.append(inputs[0].double())

        handle = block.mlp.mlp[3].register_forward_pre_hook(observe)
        try:
            for portion in packed.split(24):
                host.forward(inputs_embeds=portion)
        finally:
            handle.remove()
        a = torch.cat(captures, dim=1).flatten(0,1)
        mean = a.mean(1, keepdim=True)
        sd = (a.var(1, keepdim=True, correction=0) + block.mlp.mlp[3].eps).sqrt()
        direct = (a[:, selected] @ columns.T)/sd
        shared = (mean/sd)*columns.sum(1)
        seen[str(layer)] = {"pre_normalization_rms": float(a[:, selected].square().mean().sqrt()),
                            "median_denominator": float(sd.median()),
                            "mean_write_rms": float(shared.square().mean().sqrt()),
                            "direct_write_rms": float(direct.square().mean().sqrt()),
                            "projected_rms": float((direct-shared).square().mean().sqrt())}
    return seen


def direct_patch(host, packed, slots):
    handles = []
    for i, idx in slots.items():
        block = host.blocks[i]
        active = {}

        def before(_module, args, cache=active):
            cache["value"] = args[0]

        def replace(_module, args, cache=active, index=idx, eps=block.mlp.mlp[3].eps):
            values = cache["value"]
            sigma = (values.var(dim=-1, keepdim=True, correction=0)+eps).sqrt()
            corrected = args[0].clone()
            corrected[..., index] = (values/sigma)[..., index]
            return (corrected,)
        handles += [block.mlp.mlp[3].register_forward_pre_hook(before), block.out.register_forward_pre_hook(replace)]
    try:
        return raster_logits(host, packed)
    finally:
        for handle in handles:
            handle.remove()


def ideal_features(task, pixels):
    source = task.source
    refs = reference_indices(source.labels, 40)
    vision, t = source.vision, source.spec

    def features(x):
        x = torch.nn.functional.normalize(x.double())
        return torch.cat((x @ vision.literal.T, t["strength"]*(x @ vision.haar.T).abs()), dim=1)

    observed = features(pixels)
    template = torch.nn.functional.normalize(features(source.training[refs]))
    return 16*(math.sqrt(128/(1+.65**2))*(observed @ template.T)-t["cutoff"])


def feature_residual_patch(host, packed, requested_gate, indices, multiplier):
    block = host.blocks[5]
    # Use the shared homogeneous projection once. The row-space correction leaves its orthogonal complement unchanged.
    readout = torch.cat((block.reads[indices].double(), block.updates[indices[:1]].double()))
    norms = readout.norm(dim=1).clamp_min(1e-12)
    inverse = torch.linalg.pinv(readout.T/norms)
    desired = torch.cat((requested_gate, torch.full((len(packed),1), multiplier, dtype=torch.float64)), dim=1)/norms
    output, errors = [], []
    for raster, target in zip(packed.split(24), desired.split(24), strict=True):
        def change(_module, args):
            original = args[0].double()
            d = target.unsqueeze(0) - original @ (readout.T/norms)
            amended = original + d @ inverse
            error = ((amended @ (readout.T/norms) - target.unsqueeze(0))*norms).abs().amax()
            errors.append(float(error))
            return (amended.float(),)
        handle = block.entry.register_forward_pre_hook(change)
        try:
            output.append(host.head(host.forward(inputs_embeds=raster)[:, -1]))
        finally:
            handle.remove()
    return torch.cat(output), max(errors)


@torch.inference_mode()
def run():
    host, task, rebuild, _, _, _ = get_state("gptbert")
    development, d = images("development")
    held, y, _ = image_sets()["optdigits_writer_pool"]
    scale_path = OUT.parent.parent / "results/multimodal/gptbert/centered_lowering.json"
    repair = read(scale_path)
    vocabulary = task.vocab["digit"]
    axes, lexical_margins = host.lexical(vocabulary)
    complete = {"vocabulary": vocabulary, "analytic_axis_margins": lexical_margins, "arms": {}}
    for overlay_name in ("native", "joint", "centered_joint"):
        host.reset()
        if overlay_name != "native":
            overlay(host, f"gptbert/{overlay_name}")
        host.verify_head()
        scale = int(overlay_name == "centered_joint")
        selected = {i: rebuild[i].order[:n+scale] for i,n in ((4,80),(5,74))}
        output = {}
        for panel, photo, gold in (("development", development, d), ("writer_pool", held, y)):
            packed = task.pack_visual(photo, task.digit_marker)
            original = raster_logits(host, packed)
            score = {"checkpoint": accuracy(host, original, gold, vocabulary),
                     "activation_probe": gate_trace(host, packed, selected)}
            residual = host.forward(inputs_embeds=packed)[:, -1]
            # Token axes here are a head-level diagnostic, with labels used only to choose the forced target injection.
            output_axis = axes[:, gold].T.float()
            axis_changes = {}
            for amplitude in (.25,.5,1.,2.,4.,16.):
                alpha = amplitude*math.sqrt(host.width)
                axis_changes[str(amplitude)] = {
                    "isolated_head_axis": accuracy(host, host.head(alpha*output_axis), gold, vocabulary),
                    "injected_head_axis": accuracy(host, host.head(residual+alpha*output_axis), gold, vocabulary)}
            score["head_axis_diagnostic"] = axis_changes
            if overlay_name != "native":
                score["direct_only"] = accuracy(host, direct_patch(host, packed, selected), gold, vocabulary)
                gain = repair["diagnostic"]["5"]["up_multiplier_scale"] if scale else 1.
                patched, residual_error = feature_residual_patch(host, packed, ideal_features(task, photo),
                                                                  selected[5][:40], gain)
                score["ideal_feature_rowspace_patch"] = accuracy(host, patched, gold, vocabulary)
                score["ideal_gate_absolute_residual"] = residual_error
            output[panel] = score
        complete["arms"][overlay_name] = output
        print(overlay_name, output["writer_pool"]["checkpoint"], output["writer_pool"].get("direct_only"),
              output["writer_pool"].get("ideal_feature_rowspace_patch"), flush=True)
    write_once(OUT / "gptbert" / "causal_recognition.json", report(host, complete, "gptbert_causal_recognition"))


if __name__ == "__main__":
    run()
