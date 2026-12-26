"""Test whether final-layer inputs carry the installed digit vote on CPU."""

import argparse
import json
import os
from pathlib import Path

from arr_followup import execution
from inference import torch
from multimodal_hosts import OUT, StudyHost, read
from multimodal_study import trace
from replication_core import sentence_batches
from replication_inventory import digest
from replication_study import active_apply, fit_bindings
from visual_pilot import load_digits

from cpu_placement import BLUEPRINT, HERE, prepare, source_programs
from replay import words


FIT_PROMPT = "What digit is shown? Answer:"
TEST_PROMPT = "Which numeral appears in this raster? Answer:"
FIT_DELAYS = (0, 2)
TEST_DELAYS = (0, 1, 2, 4, 8)
RIDGE = 0.01


def features(host, raster, slots, bank_labels, prompt, delays):
    votes, states = [], []
    classes = torch.nn.functional.one_hot(bank_labels, num_classes=10).float()

    def vote_hook(_module, args):
        votes.append(args[0][:, 0, slots] @ classes)

    def state_hook(_module, args):
        states.append(args[0][:, -1].clone())

    hooks = [host.blocks[4].out.register_forward_pre_hook(vote_hook),
             host.blocks[5].entry.register_forward_pre_hook(state_hook)]
    try:
        word = words(host, " .", "cpu")
        query = words(host, prompt, "cpu")
        if word.shape[1] != 1:
            raise ValueError("The neutral continuation must tokenize to one token")
        for delay in delays:
            for batch in raster.split(24):
                joined = torch.cat((batch, word.expand(len(batch), delay, -1), query.expand(len(batch), -1, -1)), dim=1)
                host.forward(inputs_embeds=joined)
    finally:
        for hook in hooks:
            hook.remove()
    return torch.cat(states).double(), torch.cat(votes)


def ridge_predict(train, target, test):
    center = train.mean(dim=0)
    inputs = train - center
    gram = inputs.T @ inputs
    ridge = RIDGE * gram.diag().mean().clamp_min(1e-12)
    targets = torch.nn.functional.one_hot(target, num_classes=10).double()
    prior = targets.mean(dim=0)
    coefficients = torch.linalg.solve(gram + ridge * torch.eye(len(gram), dtype=gram.dtype), inputs.T @ (targets - prior))
    return ((test - center) @ coefficients + prior).argmax(dim=-1)


@torch.inference_mode()
def run(name, output):
    if not os.environ.get("SLURM_JOB_ID") or torch.get_num_threads() != 2:
        raise RuntimeError("The probe must run with two threads under Slurm")
    protocol_path = HERE / "placement_protocol.json"
    protocol = read(protocol_path)
    panel = torch.load(HERE / "placement_inputs.pt", map_location="cpu", weights_only=True)
    cohort = panel["cohorts"]
    if cohort["protocol_sha256"] != digest(protocol_path):
        raise ValueError("The cohort does not belong to the locked placement protocol")
    host = StudyHost(name)
    earlier = read(Path("runs/3712433") / f"{name}.json")
    layout = read(OUT / name / "layout.json")["vocab"]
    traces = trace(host, sentence_batches(host, panel["calibration"]))
    src = source_programs()
    places = protocol["placements"]["one_block_earlier"]
    port, image, axis, recoveries, grouping, programs, guards = prepare(host, src, traces, layout, panel, places)
    pixels, labels = load_digits("optdigits.tra")
    fit_ids, test_ids = (cohort["digit_roles"][group] for group in ("construction", "pilot"))
    fit_raster, test_raster = (image(pixels[ids], src.vision.mode) for ids in (fit_ids, test_ids))
    report = {}
    for bank, ids in cohort["digit_banks"].items():
        host.reset()
        bank_labels = labels[ids]
        _, digit = src.vision.programs(pixels[ids], bank_labels, src.spec)
        digit = digit | {"writes": axis[:, bank_labels].T * src.spec["gain"]}
        fits, bindings, _, _ = fit_bindings(host, port, programs | {"digit": {places[1]: digit}},
                                            grouping, traces, guards, recoveries)
        if [fits[i][0].tolist() for i in places] != earlier["results"]["one_block_earlier"][bank]["slot_indices"]:
            raise ValueError("The placement slot IDs changed in replay")
        active_apply(recoveries, fits, bindings)
        host.verify_head()
        slots = fits[places[1]][0][:len(bank_labels)]
        clean_fit, fit_votes = features(host, fit_raster, slots, bank_labels, FIT_PROMPT, FIT_DELAYS)
        clean_test, test_votes = features(host, test_raster, slots, bank_labels, TEST_PROMPT, TEST_DELAYS)
        host.blocks[places[1]].writes[:, slots] = 0
        mute_fit, _ = features(host, fit_raster, slots, bank_labels, FIT_PROMPT, FIT_DELAYS)
        mute_test, _ = features(host, test_raster, slots, bank_labels, TEST_PROMPT, TEST_DELAYS)
        teachers = fit_votes.argmax(dim=-1)
        truth = test_votes.argmax(dim=-1)
        clean_pred = ridge_predict(clean_fit, teachers, clean_test)
        muted_pred = ridge_predict(mute_fit, teachers, mute_test)
        truth_grid = truth.view(len(TEST_DELAYS), -1)
        torch.testing.assert_close(truth_grid, truth_grid[0].expand_as(truth_grid))
        n = len(test_ids)
        teacher_accuracy = float((truth_grid[0] == labels[test_ids]).float().mean())
        clean_accuracy = float((clean_pred == truth).float().mean())
        muted_accuracy = float((muted_pred == truth).float().mean())
        report[bank] = {"teacher_accuracy": teacher_accuracy, "active_vote_decodability": clean_accuracy,
                        "muted_vote_decodability": muted_accuracy, "calls_for_stopping_larger_readers":
                        clean_accuracy < 0.4 and clean_accuracy - muted_accuracy < 0.1,
                        "n_images": n, "targets": truth.tolist(), "active_predictions": clean_pred.tolist(),
                        "muted_predictions": muted_pred.tolist()}
        print(name, bank, "teacher", teacher_accuracy, "probe", clean_accuracy, "muted probe", muted_accuracy, flush=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump({"host": name, "execution": execution(), "cohort_sha256": digest(HERE / "placement_cohorts.json"),
                   "blueprint_sha256": digest(BLUEPRINT), "protocol_sha256": digest(protocol_path), "ridge": RIDGE,
                   "fitting_prompt": FIT_PROMPT, "test_prompt": TEST_PROMPT, "fit_delays": FIT_DELAYS,
                   "test_delays": TEST_DELAYS, "banks": report}, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=("babyllama", "tinystories"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.host, args.output)
