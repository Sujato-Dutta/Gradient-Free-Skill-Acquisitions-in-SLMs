"""Locate the frozen digit signal and test whether it reaches the answer position."""

import argparse

from arr_followup import execution, get_state, overlay
from inference import torch
from replication_inventory import digest

from data import COHORT, HERE, input_groups, images, write_once


def correct(host, states, expected, vocabulary):
    logits = host.head(states)
    labels = torch.tensor(vocabulary)[expected]
    return {"n": len(expected), "greedy": int((logits.argmax(dim=1) == labels).sum()),
            "forced": int((logits[:, vocabulary].argmax(dim=1) == expected).sum())}


@torch.inference_mode()
def run(name):
    host, task, *_ = get_state(name, reconstruct=False)
    overlay(host, f"{name}/joint")
    host.verify_head()
    pixels, target = images("development")
    packed = task.pack_visual(pixels, task.digit_marker)
    rows = [{"image": i, "text": "Which digit is shown? Answer:"} for i in range(len(pixels))]
    image = host.forward(inputs_embeds=packed)[:, -1]
    observed, position_zero, attn_raster, marker_at_packed, marker_at_query = [], [], [], [], []
    block = host.blocks[4]
    marker = task.port.map @ task.digit_marker

    def trace(_module, arguments):
        normalized = block.coordinates(arguments[0].double())
        marker_at_packed.extend((normalized[:, 0] @ marker).tolist())
        marker_at_query.extend((normalized[:, -1] @ marker).tolist())

    hook = block.entry.register_forward_pre_hook(trace)
    try:
        for _, args in input_groups(host, rows, packed):
            out = host.base(**args, output_attentions=True, use_cache=False)
            observed.append(out.last_hidden_state[:, -1])
            position_zero.append(out.last_hidden_state[:, 0])
            if out.attentions is not None:
                attn_raster.append(torch.stack([a[:, :, -1, 0] for a in out.attentions], dim=1))
    finally:
        hook.remove()
    mixed = torch.cat(observed)
    pos0 = torch.cat(position_zero)
    vocab = task.vocab["digit"]
    columns = task.modal["digit"]["writes"].double().T
    basis, singular, _ = torch.linalg.svd(columns, full_matrices=False)
    basis = basis[:, singular > singular[0]*1e-6].float()
    transplanted = mixed + ((image-mixed) @ basis) @ basis.T
    report = {"execution": execution(), "cohort_sha256": digest(COHORT), "raster": correct(host, image, target, vocab),
              "mixed_at_image": correct(host, pos0, target, vocab), "mixed_at_answer": correct(host, mixed, target, vocab),
              "digit_write_span_transplant": correct(host, transplanted, target, vocab),
              "full_answer_state_transplant": correct(host, image, target, vocab),
              "first_state_max_abs_difference": float((image-pos0).abs().max()),
              "early_digit_marker_at_image_median": float(torch.tensor(marker_at_packed).median()),
              "early_digit_marker_at_answer_median": float(torch.tensor(marker_at_query).median())}
    if attn_raster:
        values = torch.cat(attn_raster)
        report["last_query_attention_to_raster"] = {
            "median_per_layer_across_inputs_and_heads": values.transpose(0, 1).flatten(1).median(1).values.tolist(),
            "last_layer_median_by_head": values[:, -1].median(0).values.tolist(),
            "last_layer_max_by_head": values[:, -1].max(0).values.tolist()}
    write_once(HERE / f"{name}_diagnostic.json", report)
    print(name, report["raster"], report["mixed_at_answer"], report["digit_write_span_transplant"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("host", choices=("babyllama", "tinystories"))
    run(cli.parse_args().host)
