"""Decompose the frozen permutation pilot without changing its decision gate."""

import argparse
import csv
from pathlib import Path
import json

import numpy as np

from summarize_low_gain import HERE, ROOT, digest, read


def paired_ratio(numerator, denominator, draws):
    """Resample images within gold classes, preserving all paired observations."""
    classes = np.arange(10)[None, :, None]
    denominator = np.asarray(denominator, dtype=float).reshape(10, -1)
    numerator = np.asarray(numerator, dtype=float).reshape(denominator.shape)
    if not denominator.sum():
        return {"point": None, "ci95": [None, None], "denominator": 0}
    counts = denominator[classes, draws].sum(axis=(1, 2))
    sums = numerator[classes, draws].sum(axis=(1, 2))
    means = sums[counts > 0] / counts[counts > 0]
    return {"point": float(numerator.sum() / denominator.sum()),
            "ci95": np.quantile(means, (.025, .975)).tolist(),
            "denominator": int(denominator.sum())}


def analyze(original, changed, expected, replacement, verified, valid_ids, draws, margins=None):
    selected = np.broadcast_to(verified, original.shape)

    def measure(values, mask=selected):
        return paired_ratio(np.where(mask, values, 0).sum(axis=0), mask.sum(axis=0), draws)

    originally_correct, follows = original == expected, changed == replacement
    emitted_original, emitted_changed = np.isin(original, valid_ids), np.isin(changed, valid_ids)
    kinds = ("original_teacher", "new_teacher", "unrelated_digit", "non_digit")

    def classify(tokens, is_digit):
        return np.select([tokens == expected, tokens == replacement, is_digit], [0, 1, 2], default=3)

    old_kind, new_kind = classify(original, emitted_original), classify(changed, emitted_changed)
    matrix = {old: {new: int((selected & (old_kind == i) & (new_kind == j)).sum())
                    for j, new in enumerate(kinds)} for i, old in enumerate(kinds)}
    result = {"paired_transitions": matrix,
              "registered_following": measure(follows),
              "conditional_fidelity": measure(follows, selected & originally_correct),
              "digit_emission": {"original": measure(emitted_original), "permuted": measure(emitted_changed),
                                 "paired_change": measure(emitted_changed.astype(int) - emitted_original)},
              "teacher_agreement_among_digit_emissions": {
                  "original": measure(originally_correct, selected & emitted_original),
                  "permuted": measure(follows, selected & emitted_changed),
                  "paired_change_among_both_emitting": measure(
                      follows.astype(int) - originally_correct, selected & emitted_original & emitted_changed)}}
    if margins is not None:
        original_margin, changed_margin = margins
        transfer = np.asarray(changed_margin) - np.asarray(original_margin)
        result["relative_logit_transfer"] = {
            "all_verified": measure(transfer),
            "permuted_other_vocabulary_winner": measure(transfer, selected & ~emitted_changed)}
    return result


def summarize(archive, logit_archive=None, root=ROOT):
    protocol_path = HERE / "permutation_protocol.json"
    protocol = read(protocol_path)
    cohort = read(HERE / "placement_cohorts.json")
    layout = read(root / "results/multimodal/tinystories/layout.json")
    digits = np.asarray(layout["vocab"]["digit"])
    label_path = root / "assets/vision/optdigits.tra"
    if digest(label_path) != cohort["optdigits_train_sha256"]:
        raise ValueError("The OptDigits file differs from the frozen selection source")
    labels = np.loadtxt(label_path, delimiter=",", usecols=(64,), dtype=int)[cohort["digit_roles"]["selection"]]
    if not np.array_equal(labels, np.repeat(np.arange(10), 20)):
        raise ValueError("Expected the frozen class-balanced selection order")
    draws = np.random.default_rng(protocol["bootstrap_seed"]).integers(0, 20, (protocol["bootstrap_draws"], 10, 20))
    rows = {}
    for bank in protocol["banks"]:
        path = archive / f"tinystories-{bank}.json"
        saved = read(path)
        if (saved["protocol_sha256"] != digest(protocol_path) or saved["bank"] != bank
                or saved["selection_ids"] != cohort["digit_roles"]["selection"]
                or saved["passed"] or not saved["restore_exact"]):
            raise ValueError(f"Frozen pilot mismatch for bank {bank}")
        logits = None if logit_archive is None else read(logit_archive / f"tinystories-{bank}.json")["reference"]
        if logits is not None and logits["pilot_sha256"] != digest(path):
            raise ValueError("Logit replay and archived pilot differ in provenance")
        original = np.asarray(saved["baseline_suffix_ids"])
        teacher = np.asarray(saved["teacher"])
        local = np.asarray(saved["local_ids"])
        shifts = {}
        for shift in protocol["permutations"]:
            row = saved["permutations"][str(shift)]
            new = (teacher + shift) % len(digits)
            verified = (local == digits[teacher]) & (row["permuted_local_ids"] == digits[new]) & (row["permuted_teacher"] == new)
            if row["verified_local_switches"] != verified.sum():
                raise ValueError("Archived verified switches do not match replayed eligibility")
            margins = None
            if logits is not None:
                values = logits["shifts"][str(shift)]
                margins = values["original_margin"], values["permuted_margin"]
            result = analyze(original, np.asarray(row["permuted_token_ids"]), digits[teacher], digits[new],
                             verified, digits, draws, margins)
            if not np.isclose(result["registered_following"]["point"], row["verified_following"]):
                raise ValueError("Recomputed following disagrees with the frozen pilot")
            shifts[str(shift)] = result
        rows[bank] = {"pilot_sha256": digest(path), "permutations": shifts}
    return {"scope": "Exploratory analysis of frozen development predictions. The original 70% gate remains failed.",
            "emission_definition": "Top-1 is one of the ten frozen benchmark vocabulary IDs. Other IDs, including alternative spellings, are counted outside that set.",
            "bootstrap_unit": "Image within gold class, paired across conditions and clustered over all five delays.",
            "logits_available": logit_archive is not None, "banks": rows}


def export_trials(archive, logit_archive, output):
    protocol = read(HERE / "permutation_protocol.json")
    digits = read(ROOT / "results/multimodal/tinystories/layout.json")["vocab"]["digit"]
    with output.open("x", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(("bank", "shift", "image_id", "delay", "teacher", "shifted_target", "permuted_teacher",
                        "local_switch_verified", "original_suffix_id", "permuted_suffix_id",
                        "original_kind", "permuted_kind", "relative_logit_transfer"))
        for bank in protocol["banks"]:
            saved = read(archive / f"tinystories-{bank}.json")
            replay = read(logit_archive / f"tinystories-{bank}.json")["reference"]
            for shift in protocol["permutations"]:
                row = saved["permutations"][str(shift)]
                margins = replay["shifts"][str(shift)]
                for k, delay in enumerate(protocol["delays"]):
                    for i, image_id in enumerate(saved["selection_ids"]):
                        teacher = saved["teacher"][i]
                        shifted = (teacher + shift) % len(digits)
                        verified = (saved["local_ids"][i] == digits[teacher]
                                    and row["permuted_local_ids"][i] == digits[shifted]
                                    and row["permuted_teacher"][i] == shifted)
                        original = saved["baseline_suffix_ids"][k][i]
                        changed = row["permuted_token_ids"][k][i]

                        def kind(token_id):
                            if token_id == digits[teacher]:
                                return "original_teacher"
                            if token_id == digits[shifted]:
                                return "new_teacher"
                            return "unrelated_digit" if token_id in digits else "non_digit"

                        delta = margins["permuted_margin"][k][i] - margins["original_margin"][k][i]
                        table.writerow((bank, shift, image_id, delay, teacher, shifted, row["permuted_teacher"][i],
                                        int(verified), original, changed, kind(original), kind(changed), delta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--logits", type=Path)
    parser.add_argument("--trials", type=Path, help="Export one matched row per bank, shift, image and delay.")
    args = parser.parse_args()
    data = summarize(args.archive, args.logits)
    serialized = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    if args.output.exists():
        if read(args.output) != data:
            raise ValueError("Existing analysis differs from the checked inputs")
    else:
        with args.output.open("xb") as stream:
            stream.write(serialized)
    if args.trials:
        if args.logits is None:
            parser.error("--trials requires the exact logit replay")
        export_trials(args.archive, args.logits, args.trials)
