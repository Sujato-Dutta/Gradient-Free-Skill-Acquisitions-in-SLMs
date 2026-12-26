"""Localize the installed vote and measure three diagnostic transport ceilings."""

import argparse
import json
import os
from pathlib import Path

from arr_followup import execution
from cpu_placement import HERE, prepare, source_programs
from cpu_vote_probe import FIT_DELAYS, FIT_PROMPT, TEST_DELAYS, TEST_PROMPT, ridge_predict
from inference import torch
from multimodal_hosts import OUT, StudyHost, read
from multimodal_study import trace
from replication_core import sentence_batches
from replication_inventory import digest
from replication_study import active_apply, fit_bindings
from replay import words
from visual_pilot import load_digits


SITES = ("after_prototypes_image", "before_attention_image", "after_attention_answer",
         "final_mlp_input_answer", "final_residual_answer")
CONDITIONS = ("correct", "wrong_class", "shuffled", "random")
CONTROLS_SEED = 60219


def entries(host, raster, prompt, delays):
    period = words(host, " .", "cpu")
    question = words(host, prompt, "cpu")
    if period.shape[1] != 1:
        raise ValueError("Expected exactly one token for the fixed delay")
    for delay in delays:
        for batch in raster.split(24):
            yield torch.cat((batch, period.expand(len(batch), delay, -1), question.expand(len(batch), -1, -1)), dim=1)


def components(host):
    if host.name == "babyllama":
        layer = host.base.layers[-1]
        module = layer.self_attn
        return layer, module, module.o_proj, module.num_key_value_groups
    layer = host.base.h[-1]
    module = layer.attn.attention
    return layer, module, module.out_proj, 1


def collect(host, raster, prompt, delays, slots, bank_labels, capture_attention):
    layer, attention, _, _ = components(host)
    collected = {key: [] for key in (*SITES, "vote")}
    if capture_attention:
        collected.update({"attention_mass": [], "image_value": []})

    def record(key, select):
        def save(_module, _args, output):
            collected[key].append(select(output).clone())
        return save

    def input_at(key, position):
        def save(_module, args):
            collected[key].append(args[0][:, position].clone())
        return save

    one_hot = torch.nn.functional.one_hot(bank_labels, num_classes=10).float()

    def vote(_module, args):
        collected["vote"].append(args[0][:, 0, slots] @ one_hot)

    final = host.blocks[5]
    hooks = [host.blocks[4].out.register_forward_pre_hook(vote),
             layer.register_forward_pre_hook(input_at("after_prototypes_image", 0)),
             attention.q_proj.register_forward_pre_hook(input_at("before_attention_image", 0)),
             final.norm.register_forward_pre_hook(input_at("after_attention_answer", -1)),
             final.entry.register_forward_pre_hook(input_at("final_mlp_input_answer", -1)),
             layer.register_forward_hook(record("final_residual_answer", lambda x: (x[0] if isinstance(x, tuple) else x)[:, -1]))]
    if capture_attention:
        hooks.extend((attention.register_forward_hook(record("attention_mass", lambda x: x[1][:, :, -1, 0])),
                      attention.v_proj.register_forward_hook(record("image_value", lambda x: x[:, 0]))))
    try:
        for batch in entries(host, raster, prompt, delays):
            host.forward(inputs_embeds=batch)
    finally:
        for hook in hooks:
            hook.remove()
    return {key: torch.cat(values) for key, values in collected.items()}


def summarize_sites(active_fit, mute_fit, active_eval, mute_eval, axis):
    truth = active_eval["vote"].argmax(dim=-1)
    target_fit = active_fit["vote"].argmax(dim=-1)
    unit = torch.linalg.svd(axis.double(), full_matrices=False).U
    report = {}
    for name in SITES:
        fit_delta = (active_fit[name] - mute_fit[name]).double()
        delta = (active_eval[name] - mute_eval[name]).double()
        norm = delta.norm(dim=1)
        reference = active_eval[name].double().norm(dim=1).clamp_min(1e-12)
        alignment = (delta @ unit).norm(dim=1) / norm.clamp_min(1e-12)
        predict = ridge_predict(fit_delta, target_fit, delta)
        correctness = (predict == truth).reshape(len(TEST_DELAYS), -1)
        report[name] = {"median_delta_norm": float(norm.median()), "median_relative_norm": float((norm / reference).median()),
                        "median_vote_span_alignment": float(alignment.median()),
                        "delta_vote_accuracy": float(correctness.double().mean()),
                        "accuracy_by_delay": correctness.double().mean(dim=1).tolist(),
                        "active_vote_accuracy": float((ridge_predict(active_fit[name].double(), target_fit, active_eval[name].double()) == truth).double().mean()),
                        "muted_vote_accuracy": float((ridge_predict(mute_fit[name].double(), target_fit, mute_eval[name].double()) == truth).double().mean())}
    return report


def norm_match(x, norm):
    return x * (norm / x.norm(dim=1, keepdim=True).clamp_min(1e-12))


def donor_index(teacher):
    n = len(teacher)
    order = torch.arange(n)
    rng = torch.Generator().manual_seed(CONTROLS_SEED)
    options = (teacher[:, None] != teacher[None, :])
    if not options.any(dim=1).all():
        raise ValueError("A wrong-class donor is required for every example")
    wrong = torch.rand((n, n), generator=rng).masked_fill(~options, -1).argmax(dim=1)
    shuffled = torch.randperm(n, generator=rng)
    # Cycle through the random order to ensure that no image donates to itself.
    donors = torch.empty_like(shuffled)
    donors[shuffled] = shuffled.roll(1)
    return {"correct": order, "wrong_class": wrong, "shuffled": donors}


def ceiling(host, raster, active, muted, training, muted_training, digits, host_labels):
    _, attention, proj, value_groups = components(host)
    size = attention.head_dim
    n = len(raster)
    lane_map = torch.arange(proj.in_features // size) // value_groups
    projected_dims = proj.weight.detach().T.reshape(-1, size, proj.out_features)
    fit_values = (training["image_value"] - muted_training["image_value"]).reshape(len(training["vote"]), -1, size)
    transported = torch.einsum("bhd,hdm->bhm", fit_values[:, lane_map], projected_dims)
    head_scores = (transported.norm(dim=-1) * training["attention_mass"]).mean(dim=0)
    head = int(head_scores.argmax())
    selected = slice(head * size, (head + 1) * size)
    kv_head = int(lane_map[head])
    kv_slice = slice(kv_head * size, (kv_head + 1) * size)
    decode = torch.linalg.pinv(projected_dims[head].double()).float()
    teacher = active["vote"][:n].argmax(dim=-1)
    image_value = active["image_value"][:n, kv_slice]
    write = active["after_prototypes_image"][:n] - muted["after_prototypes_image"][:n]
    head_code = write @ decode
    index = donor_index(teacher)
    rng = torch.Generator().manual_seed(CONTROLS_SEED + 1)

    def donors(values):
        random = norm_match(torch.randn(values.shape, generator=rng), values.norm(dim=1, keepdim=True))
        return {name: values[ids] for name, ids in index.items()} | {"random": random}

    source = {"forced_attention": donors(image_value), "value_path": donors(head_code),
              "pre_reader": donors(write)}
    result = {}
    for diagnostic, cases in source.items():
        result[diagnostic] = {}
        for condition, donor in cases.items():
            outputs, offset = [], 0
            for batch in entries(host, raster, TEST_PROMPT, TEST_DELAYS):
                rows = torch.arange(offset, offset + len(batch))
                payload = donor[rows % n]

                def patch(_module, args):
                    changed = args[0].clone()
                    if diagnostic == "forced_attention":
                        # The joined head output of a one-hot attention row is that image's value.
                        changed[:, -1, selected] = payload
                    elif diagnostic == "value_path":
                        # Apply the diagnostic image value change only to the selected answer head.
                        changed[:, -1, selected] += active["attention_mass"][rows, head, None] * payload
                    else:
                        changed[:, -1] += payload
                    return (changed, *args[1:])

                module = host.blocks[5].norm if diagnostic == "pre_reader" else proj
                hook = module.register_forward_pre_hook(patch)
                try:
                    scores = host.head(host.forward(inputs_embeds=batch)[:, -1])
                    outputs.append(torch.stack((scores.argmax(dim=1), scores[:, digits].argmax(dim=1)), dim=1))
                finally:
                    hook.remove()
                offset += len(batch)
            top, choice = torch.cat(outputs).T
            result[diagnostic][condition] = {"accuracy": float((top == digits[host_labels.repeat(len(TEST_DELAYS))]).double().mean()),
                "forced_accuracy": float((choice == host_labels.repeat(len(TEST_DELAYS))).double().mean()),
                "teacher_agreement": float((top == digits[teacher.repeat(len(TEST_DELAYS))]).double().mean()),
                "donor_following": (float((top == digits[teacher[index[condition]].repeat(len(TEST_DELAYS))]).double().mean())
                                    if condition in index else None), "top_ids": top.tolist(), "restricted_labels": choice.tolist()}
    return {"selected_head": head, "kv_head": kv_head, "native_image_attention_mean": float(active["attention_mass"][:, head].mean()),
            "head_selection_scores": head_scores.tolist(), "donor_indices": {k: v.tolist() for k, v in index.items()}, "conditions": result}


@torch.inference_mode()
def run(name, output):
    if not os.environ.get("SLURM_JOB_ID") or torch.get_num_threads() != 2:
        raise RuntimeError("The transport diagnostic requires two CPU threads under Slurm")
    protocol_path = HERE / "placement_protocol.json"
    protocol = read(protocol_path)
    panel = torch.load(HERE / "placement_inputs.pt", map_location="cpu", weights_only=True)
    cohort = panel["cohorts"]
    if cohort["protocol_sha256"] != digest(protocol_path):
        raise ValueError("Placement protocol mismatch")
    host = StudyHost(name)
    layout = read(OUT / name / "layout.json")["vocab"]
    digits = torch.tensor(layout["digit"])
    traces = trace(host, sentence_batches(host, panel["calibration"]))
    src = source_programs()
    places = protocol["placements"]["one_block_earlier"]
    port, image, axis, recoveries, grouping, programs, guards = prepare(host, src, traces, layout, panel, places)
    pixels, labels = load_digits("optdigits.tra")
    fit_ids, test_ids = (cohort["digit_roles"][role] for role in ("construction", "pilot"))
    fit_raster, test_raster = (image(pixels[ids], src.vision.mode) for ids in (fit_ids, test_ids))
    earlier = read(Path("runs/3712433") / f"{name}.json")
    result = {}
    for bank, ids in cohort["digit_banks"].items():
        host.reset()
        bank_labels = labels[ids]
        _, digit = src.vision.programs(pixels[ids], bank_labels, src.spec)
        digit = digit | {"writes": axis[:, bank_labels].T * src.spec["gain"]}
        fits, bindings, _, _ = fit_bindings(host, port, programs | {"digit": {places[1]: digit}}, grouping, traces, guards, recoveries)
        if [fits[i][0].tolist() for i in places] != earlier["results"]["one_block_earlier"][bank]["slot_indices"]:
            raise ValueError("Placement slot sequence changed")
        active_apply(recoveries, fits, bindings)
        slots = fits[places[1]][0][:len(bank_labels)]
        active_fit = collect(host, fit_raster, FIT_PROMPT, FIT_DELAYS, slots, bank_labels, True)
        active = collect(host, test_raster, TEST_PROMPT, TEST_DELAYS, slots, bank_labels, True)
        slot_writes = host.blocks[places[1]].writes[:, slots].clone()
        host.blocks[places[1]].writes[:, slots] = 0
        mute_fit = collect(host, fit_raster, FIT_PROMPT, FIT_DELAYS, slots, bank_labels, True)
        muted = collect(host, test_raster, TEST_PROMPT, TEST_DELAYS, slots, bank_labels, True)
        host.blocks[places[1]].writes[:, slots] = slot_writes
        host.verify_head()
        result[bank] = {"sites": summarize_sites(active_fit, mute_fit, active, muted, axis),
                        "transport": ceiling(host, test_raster, active, muted, active_fit, mute_fit, digits, labels[test_ids])}
        print(name, bank, {k: round(v["delta_vote_accuracy"], 3) for k, v in result[bank]["sites"].items()}, flush=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump({"host": name, "execution": execution(), "cohort_sha256": digest(HERE / "placement_cohorts.json"),
                   "protocol_sha256": digest(protocol_path), "fit_prompt": FIT_PROMPT, "test_prompt": TEST_PROMPT,
                   "fit_delays": FIT_DELAYS, "test_delays": TEST_DELAYS, "banks": result}, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=("babyllama", "tinystories"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.host, args.output)
