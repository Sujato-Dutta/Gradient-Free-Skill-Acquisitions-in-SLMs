"""Check whether a fixed gain change resolves the dot circuit's greedy readout gap."""

import argparse
from pathlib import Path

from inference import CPU_IDS, Experiment, torch
from capacity_repair import training_replay
from pilot import write
from preservation import sentence_losses, sequence_batches, text_result
from scope_circuit import carrier_basis
from scope_pilot import hash_file
from validation import ROOT, paired_delta, read, training_bundle, verify_archive
from validation_data import text_cohort
from validation_extensions import DotProduct, evaluate_dot, run_program


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    args = parser.parse_args()
    verify_archive()
    plan = ROOT / "emission_forecast.json"
    setup = {"source_sha256": hash_file(Path(__file__)), "cpu_ids": CPU_IDS, "gain_factors": [1, 4],
             "circuit_spline_step": 0.5, "new_uniform_seed": 471039, "new_uniform_examples": 512,
             "hypothesis": "Greedy emission accuracy rises with a fixed fourfold gain, with unchanged early register"}
    if args.stage == "plan":
        if plan.exists():
            raise FileExistsError("Refusing to replace the readout forecast")
        write(plan, setup)
        print("Frozen dot emission forecast", hash_file(plan), flush=True)
        return
    if read(plan) != setup:
        raise ValueError("Dot emission protocol changed")
    exp = Experiment()
    host = sequence_batches(exp, training_replay())
    native = {name: value.clone() for name, value in exp.model.state_dict().items()}
    basis, _ = carrier_basis(exp)
    scope, vision, _, _, _ = training_bundle(exp, basis)
    task = DotProduct(vision, scope, basis)
    values = torch.rand((512, 6), generator=torch.Generator().manual_seed(471039), dtype=torch.float64) * 2 - 1
    text = text_cohort()
    native_loss = sentence_losses(exp, text)
    programs = {layer: [program | {"also_protect": []}] for layer, program in task.programs(0.5).items()}
    binding = run_program(exp, native, programs, host)
    part = exp.model.gpt_neox.layers[5].mlp.dense_4h_to_h
    slot_ids = binding["5"]["programs"][0]["slots"]
    original = part.weight[:, slot_ids].clone()
    records = {}
    for gain in (1, 4):
        part.weight[:, slot_ids] = original * gain
        records[str(gain)] = {"scores": evaluate_dot(exp, task, {"uniform": values}, 0.5)["uniform"],
                              "text": text_result(sentence_losses(exp, text), native_loss)}
    one, four = (records[str(gain)]["scores"] for gain in (1, 4))
    if one["raw_accumulator"] != four["raw_accumulator"]:
        raise ArithmeticError("Readout changed the upstream dot accumulator")
    result = {"forecast": hash_file(plan), "results": records, "same_accumulator": True,
              "greedy_difference": paired_delta(four["correct"], one["correct"])}
    write(ROOT / "emission_followup.json", result)
    print("Greedy dot gain comparison", one["open"], four["open"], "of", len(values), flush=True)


if __name__ == "__main__":
    main()
