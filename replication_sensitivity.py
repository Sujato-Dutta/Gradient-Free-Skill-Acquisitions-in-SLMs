"""Freeze one host-calibrated capacity forecast on each remaining unseen family."""

import argparse
import math
from pathlib import Path

from inference import CPU_IDS, torch
from pilot import write
from replication_core import Host, Reconstruction, sentence_batches, text_nll, trace
from replication_data import texts
from replication_inventory import OUTPUT, digest, inspect
from replication_study import DOSES, capacity_fit, energy, virtual_pruning
from validation import read


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("datadecide", "gpt2"))
    args = parser.parse_args()
    if (OUTPUT / args.name / "host_curve.json").exists():
        raise FileExistsError("This forecast requires an unseen architecture in the replication")
    path = OUTPUT / args.name / "single_dose_forecast.json"
    if path.exists():
        print("Existing single-dose forecast", digest(path), flush=True)
        return
    model = inspect(args.name)
    header = read(OUTPUT / "header_inventory.json")["checkpoints"][args.name]
    if model["checkpoint_sha256"] != header["checkpoint_sha256"] or model["parameters"] != header["parameters"]:
        raise ValueError("Model differs from the verified source")
    host = Host(args.name, model["parameters"])
    train, probe, _ = texts()
    fitted = trace(host, sentence_batches(host, train))
    batches = sentence_batches(host, probe)
    observed = trace(host, batches)
    recover = {i: Reconstruction(host.blocks[i], row[0]) for i, row in fitted.items()}
    chosen, values = {}, {}
    for dose in DOSES:
        choices = capacity_fit(recover, {i: round(dose * len(r.order)) for i, r in recover.items()})
        chosen[dose] = choices
        values[dose] = energy(recover, choices, observed)[0]
    original, tokens = text_nll(host, batches)
    with virtual_pruning(recover, chosen[0.24]):
        anchor, _ = text_nll(host, batches)
    delta = float((anchor - original).sum() / tokens.sum())
    coefficient = max(0, delta) / max(1e-15, values[0.24])
    payload = {"cpu_ids": CPU_IDS, "model": args.name, "code_sha256": digest(Path(__file__)), "anchor": 0.24,
               "probe_delta_nll": delta, "coefficient": coefficient,
               "selection_conditional_on": "Pythia and BabyLlama observations only; this host has no capacity outcomes",
               "predict_ppl_ratio": {str(d): math.exp(min(40, coefficient * value)) for d, value in values.items()}}
    write(path, payload)
    path.chmod(0o444)
    print(args.name, "frozen single-dose forecast", payload["predict_ppl_ratio"], flush=True)


if __name__ == "__main__":
    main()
