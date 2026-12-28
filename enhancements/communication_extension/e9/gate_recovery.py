"""One fixed-width Qwen recovery based on the observed silent raster gates."""

import argparse
import json
import math
from pathlib import Path

from inference import torch

from cpu_frozen_followup import require_cpu, write
from cpu_placement import prepare, source_programs
from cpu_repair import gram, local_scores, muted_digit, solve
from cpu_vote_permutation import read_local
from multimodal_study import trace
from replication_core import sentence_batches
from replication_inventory import digest
from replication_study import fit_bindings
from stage_a import (DIRECT, INDIRECT, QwenHost, detect_value_targets, paired_gap,
                     qa_test, retrieval, sample, text_retention)
from stage_b_plan import row_hash
from visual_pilot import load_digits


def read_json(path):
    return json.loads(path.read_bytes())


def carrier_read(port, block, program):
    marker = program["marker"] @ port.map.T / port.factor
    amplitude = math.sqrt(port.host.width) * port.homogeneous_scale / math.sqrt(1 + port.homogeneous_scale ** 2)
    homogeneous = port.homogeneous / amplitude
    return block.native_affine(torch.stack((marker, homogeneous)), torch.zeros(2, dtype=marker.dtype))[0]


def offset(binding, positive, protected, carrier, desired, cfg):
    visual = positive @ carrier.T
    guard = protected @ carrier.T
    # A shared offset preserves all prototype rankings before the nonlinearity.
    coefficient = solve(gram(visual) + cfg["protection_weight"] * gram(guard),
                        visual.T @ desired / len(visual), cfg["ridge"])
    rows, intercept, writes, multiplier = binding
    added = coefficient @ carrier
    updated = rows + added[None]
    results = {"coefficients": coefficient.tolist(), "common_read_norm": float(added.norm()),
               "raster_offset_rms_error": float((visual @ coefficient - desired).square().mean().sqrt()),
               "guard_offset_rms": float((guard @ coefficient).square().mean().sqrt()),
               "positive_channel_fraction_before": float((positive @ rows.T > 0).double().mean()),
               "positive_channel_fraction_after": float((positive @ updated.T > 0).double().mean()),
               "guard_positive_channel_fraction_before": float((protected @ rows.T > 0).double().mean()),
               "guard_positive_channel_fraction_after": float((protected @ updated.T > 0).double().mean())}
    return (updated, intercept, writes, multiplier), results


def readpoints(host, layer, raster):
    values = []

    def capture(_module, args):
        values.append(args[0][:, 0].double().clone())

    handle = host.blocks[layer].entry.register_forward_pre_hook(capture)
    try:
        for group in raster.split(12):
            host.forward(inputs_embeds=group)
    finally:
        handle.remove()
    return torch.cat(values)


def fresh_indices(pixels, y, old, stage_b, seed, per_class):
    excluded = {row_hash(pixels[i]) for i in old}
    excluded |= {row["raster_sha256"] for row in stage_b["evaluation"]["optdigits"]}
    allowable = torch.zeros(len(pixels), dtype=torch.bool)
    for i, row in enumerate(pixels):
        fingerprint = row_hash(row)
        if fingerprint not in excluded:
            allowable[i] = True
        excluded.add(fingerprint)
    gen = torch.Generator().manual_seed(seed)
    return sample(y, per_class, gen, allowable)


@torch.inference_mode()
def run(args):
    require_cpu()
    protocol, receipt, stage_a, diagnostic, plan = map(read_json, (
        args.protocol, args.checkpoint, args.stage_a, args.layer_diagnostic, args.plan
    ))
    if stage_a["passed"] or stage_a["checks"].get("local_digit") is not False:
        raise ValueError("Recovery requires a documented local recognition failure")
    if any(x["protocol_sha256"] != digest(args.protocol) for x in (stage_a, diagnostic, plan)):
        raise ValueError("Recovery input protocols differ")
    if diagnostic["development_ids"] != stage_a["inputs"]["dev"]:
        raise ValueError("Layer diagnostics and Stage A use different development images")
    checkpoint = Path(receipt["snapshot"])
    if digest(checkpoint / "model.safetensors") != protocol["weights_sha256"]:
        raise ValueError("Checkpoint changed")
    host = QwenHost(checkpoint, protocol, receipt)
    panel = torch.load(args.panel, weights_only=True, map_location="cpu")
    if diagnostic["panel_sha256"] != digest(args.panel):
        raise ValueError("Diagnostic and recovery calibration inputs differ")
    report = {"method": "Shared marker/homogeneous gate offset with fixed original writes and slots",
              "layer_diagnostic_sha256": digest(args.layer_diagnostic), "stage_a_sha256": digest(args.stage_a)}
    cfg, limits = protocol["stage_a"], protocol["stage_a"]["limits"]
    pixels, labels = load_digits("optdigits.tra")
    heldout, truth = load_digits("optdigits.tes")
    bank = stage_a["inputs"]["prototype"]
    fit = stage_a["inputs"]["fit"]
    selected = fresh_indices(heldout, truth, stage_a["inputs"]["heldout"], plan, protocol["seed"] + 10,
                             cfg["heldout_images_per_digit"])
    vocab = stage_a["placement"]["vocab"]
    digit_tokens = torch.tensor(vocab["digit"])
    native_qa = qa_test(host)
    source = source_programs()
    native = trace(host, sentence_batches(host, panel["calibration"][:48], batch=8))
    compare = text_retention(host, panel)
    port, image, axes, recovery, grouping, programs, guards = prepare(
        host, source, native, vocab, panel, (3, 4)
    )
    teachers = labels[bank]
    _, digit = source.vision.programs(pixels[bank], teachers, source.spec)
    digit["writes"] = axes[:, teachers].T * source.spec["gain"]
    fits, bindings, details, _ = fit_bindings(
        host, port, programs | {"digit": {4: digit}}, grouping, native, guards, recovery
    )
    for i, fit_state in fits.items():
        if fit_state[0].tolist() != stage_a["placement"]["slots"][str(i)]:
            raise ValueError("Recovery must preserve the frozen slot assignments")
    marker = source.vision.mode
    test_x, test_y = heldout[selected], truth[selected]
    test_embeddings = image(test_x, marker)
    positions = fits[4][0][:len(bank)]
    classes = torch.nn.functional.one_hot(teachers, 10).float()
    for i in fits:
        recovery[i].apply(fits[i], bindings[i])
    old_vocabulary, old_vote = read_local(host, test_embeddings, host.blocks[4], positions, classes)
    raster = image(pixels[fit], marker)
    calibration = {}
    for i, key, program in ((3, "visual", programs["visual"][3]), (4, "digit", digit)):
        positive = readpoints(host, i, raster)
        # Geometry serves both visual tasks. Digit voting must leave garment
        # inputs unaffected, and both offsets protect arithmetic and text.
        inactive_modes = ("dot",) if key == "visual" else ("apparel", "dot")
        protected = torch.cat([native[i][1], *[guards[tag][i][1] for tag in inactive_modes]])
        carrier = carrier_read(port, host.blocks[i], program)
        current = bindings[i][0]
        if key == "visual":
            expected = program.get("expected", .65 * math.sqrt(128 / (1 + .65 ** 2)))
            slope = details[str(i)][key]["slope"]
            projected = positive @ carrier.T
            desired = -program.get("sharpness", 20) * slope * (projected[:, 0] - expected * projected[:, 1])
        else:
            top = (positive @ current[0].T).topk(3, dim=1).values
            # Fix the midpoint between the second- and third-ranked prototype
            # channels on construction images without using their class labels.
            desired = -.5 * (top[:, 1] + top[:, 2])
        bindings[i][0], calibration[key] = offset(current, positive, protected, carrier, desired, cfg)
        recovery[i].apply(fits[i], bindings[i])
    vocabulary, teacher_vote = read_local(host, test_embeddings, host.blocks[4], positions, classes)
    local_accuracy = float((vocabulary == digit_tokens[test_y]).double().mean())
    vote_accuracy = float((teacher_vote == test_y).double().mean())
    print("E9 recovery local", local_accuracy, "internal vote", vote_accuracy, flush=True)
    full_local = local_scores(host, lambda values, mode: port.pack(values) if mode is None else image(values, mode),
                              marker, source.basis[:, 8], source, panel, test_x, test_y, vocab)
    retention = compare()
    edited_qa = qa_test(host)
    checks = {"local_digit": local_accuracy >= limits["local_digit_accuracy"],
              "perplexity": max(x["ci95"][1] for x in retention.values()) <= limits["perplexity_ratio_upper_bound"],
              "qa": native_qa["accuracy"] - edited_qa["accuracy"] <= limits["max_qa_accuracy_loss"]}
    auxiliary_losses = {}
    for name in ("apparel", "dot"):
        old, new = stage_a["placement"]["local"][name]["greedy"], full_local[name]["greedy"]
        auxiliary_losses[name] = (old["correct"] - new["correct"]) / old["n"]
    checks["auxiliary"] = max(auxiliary_losses.values()) <= limits["max_auxiliary_accuracy_loss"]
    report.update(heldout_indices=selected.tolist(), gate_calibration=calibration, local_accuracy=local_accuracy,
                  vote_accuracy=vote_accuracy, retention=retention, local=full_local, auxiliary_losses=auxiliary_losses,
                  native_qa=native_qa, edited_qa=edited_qa, checks=checks, local_passed=all(checks.values()))
    report["paired_local"] = {
        "original_vocabulary_accuracy": float((old_vocabulary == digit_tokens[test_y]).double().mean()),
        "original_vote_accuracy": float((old_vote == test_y).double().mean()),
        "vocabulary_gain": paired_gap(vocabulary == digit_tokens[test_y], old_vocabulary == digit_tokens[test_y],
                                      test_y, protocol["seed"]),
        "vote_gain": paired_gap(teacher_vote == test_y, old_vote == test_y, test_y, protocol["seed"]),
    }
    if report["local_passed"]:
        layer = host.base.layers[-1]
        span, x, protected, targets, info = detect_value_targets(host, layer, raster, positions, cfg["delays"], panel)
        delta = solve(gram(x) + cfg["protection_weight"] * gram(protected),
                      x.T @ targets / len(x), cfg["ridge"]) / 32
        prompts, delays = (DIRECT, INDIRECT), cfg["delays"]
        placed, _ = retrieval(host, test_embeddings, test_y, digit_tokens, prompts, delays)
        layer.self_attn.v_proj.weight[span].add_(delta.T.float())
        current, raw = retrieval(host, test_embeddings, test_y, digit_tokens, prompts, delays)
        shuffled, _ = retrieval(host, test_embeddings.roll(cfg["heldout_images_per_digit"], dims=0),
                                test_y, digit_tokens, prompts, delays)
        no_image, _ = retrieval(host, None, test_y, digit_tokens, prompts, delays)
        with muted_digit(host.blocks[4], positions):
            muted, _ = retrieval(host, test_embeddings, test_y, digit_tokens, prompts, delays)
        gaps = {name: paired_gap(current, comparator, test_y, protocol["seed"]) for name, comparator in (
            ("placement", placed), ("shuffled", shuffled), ("no_image", no_image), ("muted", muted)
        )}
        final_retention = compare()
        final_qa = qa_test(host)
        final_local = local_scores(host, lambda values, mode: port.pack(values) if mode is None else image(values, mode),
                                   marker, source.basis[:, 8], source, panel, test_x, test_y, vocab)
        report["communication"] = {"gain": 1 / 32, "active": raw, "paired_gaps": gaps, "projection": info,
                                   "retention": final_retention, "qa": final_qa, "local": final_local}
        checks.update(delayed_accuracy=raw["acc"] >= limits["delayed_digit_accuracy"],
                      delayed_controls=min(row["ci95"][0] for row in gaps.values()) >= limits["advantage_over_every_control_lower_bound"],
                      delayed_perplexity=max(row["ci95"][1] for row in final_retention.values()) <= limits["perplexity_ratio_upper_bound"],
                      delayed_qa=native_qa["accuracy"] - final_qa["accuracy"] <= limits["max_qa_accuracy_loss"])
        checks["delayed_auxiliary"] = all(
            (full_local[k]["greedy"]["correct"] - final_local[k]["greedy"]["correct"]) /
            full_local[k]["greedy"]["n"] <= limits["max_auxiliary_accuracy_loss"] for k in full_local
        )
    report["passed"] = report["local_passed"] and all(checks.values())
    host.verify_head()
    if report["passed"]:
        target = args.output.with_suffix(".pt")
        with target.open("xb") as f:
            torch.save({"model": host.identity, "layers": host.layer_indices,
                        "mlp": {i: host.blocks[i].mlp.state_dict() for i in fits},
                        "value_span": (span.start, span.stop), "value_delta": delta.T.float(),
                        "port": {"map": port.map, "scale": port.scale, "homogeneous": port.homogeneous,
                                 "homogeneous_scale": port.homogeneous_scale}}, f)
        report["overlay_sha256"] = digest(target)
    write(args.output, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "checkpoint", "stage_a", "layer_diagnostic", "plan", "panel", "output"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
