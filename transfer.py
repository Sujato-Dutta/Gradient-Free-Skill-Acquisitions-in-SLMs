"""Evaluate frozen development choices on natural and nonce agreement benchmarks."""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from inference import CPU_IDS, Experiment, torch

from agreement_data import Pair
from fetch_assets import ASSETS, MODEL_REVISION
from mechanisms import calibration, edit
from pilot import measurements, paired, write


def gulordava():
    path = ASSETS / "gulordava" / "generated.tab"
    examples = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = (row["type"], row["pattern"], row["constr_id"], row["sent_id"], row["prefix"])
            if row["class"] in examples[key]:
                raise ValueError(f"Duplicate alternative for {key}")
            examples[key][row["class"]] = row["form"]
    suites = defaultdict(list)
    for (condition, pattern, construction, _, prefix), forms in examples.items():
        suites[f"gulordava/{condition}"].append(Pair(prefix, forms["correct"], forms["wrong"],
                                                     f"{pattern}:{construction}"))
    return suites


def linzen():
    directory = ASSETS / "linzen"
    text = (directory / "subj_agr_filtered.text").read_text(encoding="utf-8").splitlines()
    gold = (directory / "subj_agr_filtered.gold").read_text(encoding="utf-8").splitlines()
    suites = defaultdict(list)
    for index, (sentence, annotation) in enumerate(zip(text, gold, strict=True)):
        position, good, bad, count = annotation.split("\t")
        words = sentence.split()
        position = int(position)
        surface = words[position]
        if surface.casefold() != good.casefold():
            raise ValueError(f"Mismatch between gold and surface form on line {index + 1}")
        if surface != good and surface.islower():
            good, bad = good.lower(), bad.lower()
        key = f"linzen/{min(int(count), 3)}_attractors" + ("_or_more" if int(count) >= 3 else "")
        suites[key].append(Pair(" ".join(words[:position]), good, bad, str(index)))
    rng = random.Random(901)
    return {name: rng.sample(rows, min(len(rows), 320)) for name, rows in sorted(suites.items())}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("results/pilot.json"))
    parser.add_argument("--output", type=Path, default=Path("results/transfer.json"))
    args = parser.parse_args()
    prior = json.loads(args.pilot.read_text(encoding="utf-8"))
    if prior["quick"] or prior["model_revision"] != MODEL_REVISION:
        raise ValueError("A full development selection at the pinned revision is required")
    experiment = Experiment()
    moments = calibration(experiment)
    datasets = {name: experiment.encode(rows) for name, rows in (gulordava() | linzen()).items()}
    one_token = {name: [row for row in rows if len(row.good) == len(row.bad) == row.common + 1]
                 for name, rows in datasets.items()}
    winners = prior["selected"]
    gate = winners["gate"]
    variants = {"base": {"family": "base"}, **winners, "gate_removed": gate | {"gain": 0},
                "gate_random": gate | {"axis": "random"}, "gate_constant": gate | {"axis": "constant"}}
    manifest = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    report = {"cpu_ids": CPU_IDS, "selected": winners, "model_revision": MODEL_REVISION,
              "assets": {name: entry for name, entry in manifest.items() if name.startswith(("gulordava/", "linzen/"))},
              "evaluation": {}}
    baseline = {}
    for variant, candidate in variants.items():
        results = {}
        with edit(experiment, candidate, moments):
            for name, rows in datasets.items():
                scores, _ = experiment.score(rows)
                results[name] = measurements(rows, scores) | {"margins": scores.tolist()}
                keep = torch.tensor([len(row.good) == len(row.bad) == row.common + 1 for row in rows])
                results[name]["one_token"] = measurements(one_token[name], scores[keep])
                if variant == "base":
                    baseline[name] = scores
                else:
                    results[name]["paired_to_base"] = paired(rows, baseline[name], scores)
                    results[name]["one_token"]["paired_to_base"] = paired(one_token[name], baseline[name][keep], scores[keep])
        report["evaluation"][variant] = results
        write(args.output, report)
        print(variant, {name: (row["correct"], row["n"]) for name, row in results.items()}, flush=True)


if __name__ == "__main__":
    main()
