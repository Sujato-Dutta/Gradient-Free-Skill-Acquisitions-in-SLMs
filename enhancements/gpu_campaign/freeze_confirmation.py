"""Audit OptDigits training exposure and reserve a hash-disjoint confirmation panel."""

import argparse
import hashlib
import json
from pathlib import Path
import random

from inference import torch
from replication_data import reference_indices
from visual_pilot import sample


ROOT = Path("enhancements/gpu_campaign")
TRAIN = Path("assets/vision/optdigits.tra")
TEST = Path("assets/vision/optdigits.tes")
BANK_SEEDS = (60101, 60103, 60107, 60109, 60113)
HOLDOUT_SEED = 60127
QUESTIONS = {
    "identity": ["Give the numeral written in the image.", "Read the handwritten figure for me.",
                 "Transcribe this one-character number.", "Name the single digit you can see."],
    "parity": [["Would this number be divisible by two?", "Would this number leave a remainder when divided by two?"],
               ["Does the pictured digit have even parity?", "Does the pictured digit have odd parity?"],
               ["Is the handwritten number a multiple of two?", "Is the handwritten number an odd integer?"],
               ["Can the number shown be split into two equal whole numbers?", "Would splitting the number shown in two leave one over?"]],
}


def read(path):
    return json.loads(Path(path).read_bytes())


def rows(path):
    return [bytes(map(int, line.split(b","))) for line in path.read_bytes().splitlines()]


def digest(value):
    return hashlib.sha256(value).hexdigest()


def history(labels):
    registry = {}
    sources = {}

    def record(name, ids):
        ids = sorted(set(map(int, ids)))
        if any(i < 0 or i >= len(labels) for i in ids):
            raise ValueError(f"An OptDigits training row is out of range in {name}")
        if ids:
            registry[name] = ids

    def load(path):
        path = Path(path)
        raw = path.read_bytes()
        sources[path.as_posix()] = digest(raw)
        return json.loads(raw)

    orig = torch.tensor(load("results/vision/pilot.json")["gallery_indices"])
    small_dev = sample(labels, 5, 252, orig)
    dev = sample(labels, 9, 178913, torch.cat((orig, small_dev)))
    prior = {
        "original_visual_development": small_dev.tolist() + dev.tolist(),
        "original_visual_guard": sample(labels, 8, 24812, torch.cat((orig, dev))).tolist(),
        "capacity_guard_13": sample(labels, 13, 31014, torch.cat((orig, dev))).tolist(),
        "capacity_extra_prototypes": sample(labels, 8, 97131, torch.cat((orig, small_dev))).tolist(),
        "capacity_conservative_guard_exclusion": sample(labels, 13, 31014, orig).tolist(),
        "capacity_conservative_extra_exclusion": sample(labels, 8, 97131, orig).tolist(),
        "train_gate_round": sample(labels, 12, 41136, orig).tolist(),
        "primary_reference_superset": reference_indices(labels, 160).tolist(),
    }
    mixed = load("results/validation/vision_extension.json")["mixed_bank"]
    prior["mixed_reference_bank"] = mixed["optdigits_train_ids"]
    earlier = load("acl_paper/repro/visual_readout_audit.json")["cohorts"]
    prior["original_primary"] = earlier["primary"]["ids"]
    reasoning = sample(labels, 8, 957181, torch.tensor(prior["original_primary"] + prior["primary_reference_superset"]))
    prior["earlier_reasoning"] = reasoning.tolist()
    prior["prior_mixed_development"] = sum(load("enhancements/cohorts.json")["images"]["development"], [])
    placement = load(ROOT / "placement_cohorts.json")
    prior["current_development"] = sum(placement["digit_roles"].values(), []) + sum(placement["digit_banks"].values(), [])
    prior["current_digit_guard"] = placement["digit_guard"]
    for name, ids in prior.items():
        record(name, ids)
    historical_banks = load("results/interference/capacity.json")["arms"]
    for size, arm in historical_banks.items():
        record(f"original_interference_capacity_{size}", arm["prototype_source_indices"])
    for path in sorted(Path("results/multimodal/arr_followup").glob("*/capacity_*.json")):
        item = load(path)
        record(path.as_posix(), item.get("bank_sources", {}).get("digit_reference_ids", []))
    for pattern in ("*/capaxis_*.json", "*/dose_*.json"):
        for path in sorted(Path("enhancements/reviewer_results").glob(pattern)):
            item = load(path)
            inventory = item.get("reference_inventory", {}).get("digit", [])
            if not inventory:
                inventory = item.get("bank_sources", {}).get("digit_reference_ids", [])
            record(path.as_posix(), inventory)
    return registry, sources


def freeze():
    train, test = rows(TRAIN), rows(TEST)
    assert len(train) == 3823 and len(test) == 1797 and all(len(row) == 65 for row in train + test)
    labels = torch.tensor([row[-1] for row in train])
    registry, sources = history(labels)
    excluded_ids = set().union(*(set(ids) for ids in registry.values()))
    excluded_keys = {train[i][:-1] for i in excluded_ids} | {row[:-1] for row in test}
    used = set(excluded_keys)
    candidates = [[] for _ in range(10)]
    for i, row in enumerate(train):
        if row[:-1] not in used:
            candidates[row[-1]].append(i)
            used.add(row[:-1])
    # Reserve 20 reference rows per class for five mutually disjoint banks.
    per_class = min(80, min(map(len, candidates)) - 4 * len(BANK_SEEDS))
    if per_class <= 0:
        raise ValueError(f"Insufficient exposure-free rows per class: {list(map(len, candidates))}")
    rng = random.Random(HOLDOUT_SEED)
    holds = [rng.sample(group, per_class) for group in candidates]
    bank_pool = [sorted(set(group) - set(held)) for group, held in zip(candidates, holds, strict=True)]
    banks = {}
    for seed in BANK_SEEDS:
        rand = random.Random(seed)
        selected = [rand.sample(group, 4) for group in bank_pool]
        banks[str(seed)] = selected
        bank_pool = [sorted(set(pool) - set(ids)) for pool, ids in zip(bank_pool, selected, strict=True)]
    chosen = sum(holds, []) + sum((sum(bank, []) for bank in banks.values()), [])
    assert len(chosen) == len({train[i][:-1] for i in chosen}) and not (set(chosen) & excluded_ids)
    return {"dataset": "UCI OptDigits training split", "training_source_sha256": digest(TRAIN.read_bytes()),
            "official_test_sha256": digest(TEST.read_bytes()), "training_rows": len(train), "historical_sources": sources,
            "excluded_train_ids": sorted(excluded_ids), "historical_ids_by_source": registry,
            "covered_train_row_count_by_raster_hash": sum(row[:-1] in excluded_keys for row in train),
            "eligible_unique_rasters_by_digit": list(map(len, candidates)), "confirmation_per_digit": per_class,
            "confirmation_seed": HOLDOUT_SEED, "confirmation_ids_by_digit": holds, "banks_by_seed": banks,
            "raster_sha256": {str(i): digest(train[i][:-1]) for i in chosen}, "confirmation_templates": QUESTIONS,
            "boundary": " Answer:", "writer_ids_available": False,
            "coverage": "Rows excluded from indexed historical runs and replayable seed-based data pipelines in this checkout."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = freeze()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"Reserved {10 * result['confirmation_per_digit']} exact-raster-disjoint holdout images and "
          f"{len(BANK_SEEDS)} disjoint 40-image banks from {sum(result['eligible_unique_rasters_by_digit'])} eligible rasters.")
