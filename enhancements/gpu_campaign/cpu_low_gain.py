"""Measure the accuracy and language-retention curve for one prespecified value edit."""

import argparse
import json
import math
import os
from pathlib import Path

from arr_followup import execution
from cpu_placement import HERE, prepare, source_programs, text_panels
from cpu_repair import d2_configurations, evaluate_control, local_scores, muted_digit, parameter_inventory, protection, suffix
from cpu_transport import collect, components
from cpu_vote_probe import FIT_PROMPT
from inference import torch
from multimodal_hosts import OUT, StudyHost, read
from multimodal_study import trace
from replication_core import sentence_batches
from replication_inventory import digest
from replication_study import active_apply, fit_bindings
from visual_pilot import load_digits


def verify_anchor(trial, anchor, tolerance):
    if trial["suffix"]["image"]["top_ids"] != anchor["image"]["top_ids"]:
        raise ValueError("The repeated value-gain anchor changed image predictions")
    if trial["suffix"]["shuffled"]["top_ids"] != anchor["shuffled"]["top_ids"]:
        raise ValueError("The repeated value-gain anchor changed shuffled predictions")
    for corpus, row in trial["retention"].items():
        if not math.isclose(row["ppl_ratio"], anchor["retention"][corpus]["ppl_ratio"], rel_tol=tolerance):
            raise ValueError(f"The repeated value-gain anchor changed the {corpus} perplexity ratio")


@torch.inference_mode()
def run(bank, output):
    if not os.environ.get("SLURM_JOB_ID") or torch.get_num_threads() != 2:
        raise RuntimeError("The low-gain sweep requires two CPU threads under Slurm")
    protocol_path = HERE / "low_gain_protocol.json"
    sweep = read(protocol_path)
    base_path = HERE / "repair_protocol.json"
    if digest(base_path) != sweep["base_repair_protocol_sha256"]:
        raise ValueError("The base repair protocol changed")
    protocol = read(base_path)
    original_path = HERE / "placement_protocol.json"
    original = read(original_path)
    panel = torch.load(HERE / "placement_inputs.pt", map_location="cpu", weights_only=True)
    cohort = panel["cohorts"]
    if cohort["protocol_sha256"] != digest(original_path):
        raise ValueError("Placement cohort manifest mismatch")
    if digest(Path("assets/vision/optdigits.tra")) != cohort["optdigits_train_sha256"]:
        raise ValueError("OptDigits training rasters changed")
    name = sweep["host"]
    placement_path = Path("runs") / str(sweep["base_placement_job"]) / f"{name}.json"
    repair_path = Path("runs") / str(sweep["base_repair_job"]) / f"{name}-d2-{bank}.json"
    repairs = read(repair_path)
    matching = [row for row in repairs["trials"] if row["config"]["gain"] == sweep["repeat_anchor"]
                and row["config"]["protection_weight"] == sweep["protection_weight"]
                and row["config"]["ridge"] == sweep["relative_ridge"]]
    if len(matching) != 1:
        raise ValueError("Expected one previously measured anchor for the frozen fit")
    anchor = matching[0]
    recorded = read(placement_path)["results"]["one_block_earlier"][bank]
    host = StudyHost(name)
    vocab = read(OUT / name / "layout.json")["vocab"]
    digits = torch.tensor(vocab["digit"])
    calibration = panel["calibration"]
    traces = trace(host, sentence_batches(host, calibration))
    compare = text_panels(host, panel)
    src = source_programs()
    places = original["placements"]["one_block_earlier"]
    port, pack_image, axis, recoveries, grouping, programs, guards = prepare(host, src, traces, vocab, panel, places)

    def pack(x, marker):
        return port.pack(x) if marker is None else pack_image(x, marker)

    pixels, labels = load_digits("optdigits.tra")
    fit_ids, test_ids = (cohort["digit_roles"][role] for role in ("construction", "pilot"))
    ref_ids = cohort["digit_banks"][bank]
    fit_raster, test_raster = (pack(pixels[ids], src.vision.mode) for ids in (fit_ids, test_ids))
    bank_labels = labels[ref_ids]
    _, digit = src.vision.programs(pixels[ref_ids], bank_labels, src.spec)
    digit["writes"] = axis[:, bank_labels].T * src.spec["gain"]
    digit_layer = places[1]
    fits, bindings, _, _ = fit_bindings(host, port, programs | {"digit": {digit_layer: digit}}, grouping, traces, guards, recoveries)
    if [fits[i][0].tolist() for i in places] != recorded["slot_indices"]:
        raise ValueError("Earlier placement slot sequence changed")
    active_apply(recoveries, fits, bindings)
    host.verify_head()
    digit_block = host.blocks[digit_layer]
    digit_slots = fits[digit_layer][0][:len(ref_ids)]
    active = collect(host, fit_raster, FIT_PROMPT, (0,), digit_slots, bank_labels, False)
    with muted_digit(digit_block, digit_slots):
        muted = collect(host, fit_raster, FIT_PROMPT, (0,), digit_slots, bank_labels, False)
    apparel = pack(panel["garment_guards"], src.basis[:, 8])
    operands = torch.rand((24, 6), generator=torch.Generator().manual_seed(16313), dtype=torch.float64) * 2 - 1
    v_proj = components(host)[1].v_proj
    protected = protection(host, v_proj, calibration, fit_raster, apparel, pack(src.dot.pack(operands), None),
                           protocol["d1"]["calibration_seed"])
    spec = protocol["d2"] | {"protection_weight": [sweep["protection_weight"]],
                             "relative_ridge": [sweep["relative_ridge"]], "gain": sweep["gains"]}
    criteria = protocol["screen"]
    native_attention = parameter_inventory(host)

    def score(condition):
        return suffix(host, test_raster, labels[test_ids], digits, protocol, condition)

    trials = []
    baseline_local = repairs["baseline"]["local"]
    for config, apply, restore, _ in d2_configurations(host, active, muted, protected, sweep["value_head"], spec):
        try:
            apply()
            host.verify_head()
            conditions = evaluate_control(score)
            local = local_scores(host, pack, src.vision.mode, src.basis[:, 8], src, panel, pixels[test_ids], labels[test_ids], vocab)
            retention = compare()
            accuracies = {key: value["unrestricted"] / value["n"] for key, value in conditions.items()}
            loss = {key: (baseline_local[key]["greedy"]["correct"] - row["greedy"]["correct"]) / row["greedy"]["n"]
                    for key, row in local.items()}
            gap = accuracies["image"] - accuracies["shuffled"]
            worst_ppl = max(row["ppl_ratio"] for row in retention.values())
            checks = {"accuracy": accuracies["image"] >= criteria["accuracy"], "shuffled_gap": gap >= criteria["shuffled_gap"],
                      "local_skills": max(loss.values()) <= criteria["local_maximum_loss"], "text_retention": worst_ppl <= criteria["ppl_ratio"]}
            trial = {"config": config, "accuracy": accuracies["image"], "gap": gap, "worst_ppl_ratio": worst_ppl,
                     "local_loss": loss, "checks": checks, "passed": all(checks.values()), "suffix": conditions,
                     "local": local, "retention": retention}
            if config["gain"] == 0:
                if any(not torch.equal(value, native_attention[key]) for key, value in components(host)[1].state_dict().items()):
                    raise ValueError("Zero gain changed the attention weights")
                if any(value["top_ids"] != repairs["baseline"]["suffix"][key]["top_ids"] for key, value in conditions.items()):
                    raise ValueError("Zero gain failed to reproduce the earlier-placement baseline")
            if config["gain"] == sweep["repeat_anchor"]:
                verify_anchor(trial, anchor, sweep["anchor_relative_ppl_tolerance"])
            trials.append(trial)
            print(name, bank, f"gain={config['gain']:g} accuracy={accuracies['image']:.3f} "
                  f"gap={gap:.3f} worst_ppl={worst_ppl:.5f} passed={trial['passed']}", flush=True)
        finally:
            restore()
    with output.open("x", encoding="utf-8") as stream:
        json.dump({"host": name, "bank": bank, "execution": execution(), "protocol_sha256": digest(protocol_path),
                   "base_repair_sha256": digest(repair_path), "cohort_sha256": digest(HERE / "placement_cohorts.json"),
                   "trials": trials}, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", choices=("60013", "60017"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.bank, args.output)
