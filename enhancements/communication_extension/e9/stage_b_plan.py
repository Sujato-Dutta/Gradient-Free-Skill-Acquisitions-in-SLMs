"""Freeze mutually disjoint Qwen Stage B cohorts before scoring."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from inference import torch
from replication_inventory import digest
from stage_a import sample
from validation_data import mnist_source, reduced
from visual_pilot import load_digits


def row_hash(pixels):
    return sha256((pixels * 16).round().to(torch.uint8).numpy().tobytes()).hexdigest()


def match_rows(rows, pixels, labels):
    for row in rows:
        idx = row["id"]
        if int(labels[idx]) != row["label"] or row_hash(pixels[idx]) != row["raster_sha256"]:
            raise ValueError(f"The frozen evaluation raster changed at row {idx}")


def build(protocol, locked):
    for name, checksum in locked["hashes"].items():
        if name.startswith("assets/vision/") and digest(Path(name)) != checksum:
            raise ValueError(f"Vision source changed at {name}")
    train, train_labels = load_digits("optdigits.tra")
    test, test_labels = load_digits("optdigits.tes")
    stage_a = protocol["stage_a"]
    rng = torch.Generator().manual_seed(protocol["seed"])
    allowed = torch.ones(len(train_labels), dtype=torch.bool)
    pilot = {}
    for role, count in (("prototype", 4), ("fit", stage_a["construction_images_per_digit"]),
                        ("dev", stage_a["development_images_per_digit"])):
        ids = sample(train_labels, count, rng, allowed)
        allowed[ids] = False
        pilot[role] = ids.tolist()
    pilot["heldout"] = sample(test_labels, stage_a["heldout_images_per_digit"], rng).tolist()
    pilot_raster_hashes = {row_hash(train[i]) for role in ("prototype", "fit", "dev") for i in pilot[role]}
    pilot_raster_hashes |= {row_hash(test[i]) for i in pilot["heldout"]}

    opt_rows = locked["E5_optdigits"]
    match_rows(opt_rows, train, train_labels)
    mnist, mnist_labels = mnist_source()
    mnist_rows = locked["MNIST"]["E5"]
    mnist_selected = reduced(mnist[[row["id"] for row in mnist_rows]])
    for item, packed in zip(mnist_rows, mnist_selected, strict=True):
        if (int(mnist_labels[item["id"]]) != item["label"] or row_hash(packed) != item["raster_sha256"]
                or sha256(packed.contiguous().numpy().tobytes()).hexdigest() != item["packed_source_sha256"]):
            raise ValueError(f"Frozen MNIST raster changed at row {item['id']}")
    # The legacy E5 OptDigits cohort lacks digit 6 and is strongly imbalanced.
    # Use a new balanced official test cohort for the primary distribution shift.
    unique_test = set(pilot_raster_hashes)
    test_allowed = torch.zeros(len(test_labels), dtype=torch.bool)
    for i, raster in enumerate(test):
        fingerprint = row_hash(raster)
        if fingerprint not in unique_test:
            test_allowed[i] = True
        unique_test.add(fingerprint)
    opt_ids = sample(test_labels, 10, torch.Generator().manual_seed(protocol["seed"] + 1), test_allowed)
    evaluation = {
        "optdigits": [{"id": i, "label": int(test_labels[i]), "raster_sha256": row_hash(test[i])}
                      for i in opt_ids.tolist()],
        "mnist": [row for row in mnist_rows if row["raster_sha256"] not in pilot_raster_hashes],
    }
    eligible_legacy_optdigits = [row for row in opt_rows if row["raster_sha256"] not in pilot_raster_hashes]
    exclusion = pilot_raster_hashes | {r["raster_sha256"] for rows in evaluation.values() for r in rows}
    exclusion |= {row["raster_sha256"] for row in eligible_legacy_optdigits}
    fingerprints = [row_hash(raster) for raster in train]
    # Keep at most one row for each distinct candidate raster.
    for i, fingerprint in enumerate(fingerprints):
        if fingerprint in exclusion:
            allowed[i] = False
        exclusion.add(fingerprint)
    banks = {}
    for seed in protocol["bank_seeds"]:
        rng = torch.Generator().manual_seed(seed)
        role_ids = {}
        for role, count in (("prototype", 4), ("fit", stage_a["construction_images_per_digit"]),
                            ("dev", stage_a["development_images_per_digit"])):
            ids = sample(train_labels, count, rng, allowed)
            allowed[ids] = False
            role_ids[role] = [{"id": i, "label": int(train_labels[i]), "sha256": fingerprints[i]} for i in ids.tolist()]
        banks[str(seed)] = role_ids
    frozen = [r["sha256"] for bank in banks.values() for role in bank.values() for r in role]
    if len(set(frozen)) != len(frozen):
        raise ValueError("Stage B construction contains repeated rasters")
    if any(len({row["label"] for row in rows}) != 10 for rows in evaluation.values()):
        raise ValueError("A held-out class is missing")
    return {"stage_a_expected_ids": pilot, "banks": banks, "evaluation": evaluation,
            "optdigits_source": "optdigits.tes", "legacy_e5_optdigits_eligible": eligible_legacy_optdigits,
            "prompt_counts": {category: len(items) for category, items in locked["prompts"].items()},
            "delays": stage_a["delays"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "locked", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = build(json.loads(args.protocol.read_bytes()), json.loads(args.locked.read_bytes()))
    result.update(protocol_sha256=digest(args.protocol), prompt_manifest_sha256=digest(args.locked))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
