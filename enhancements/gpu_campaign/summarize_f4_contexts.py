"""Compare F4 against the unchanged F2 context trials, paired by image."""

import argparse
import json
from pathlib import Path

import numpy as np

from summarize_frozen_followup import Bootstrap, interval, load, mix_metrics
from summarize_low_gain import HERE, digest, read


def metrics(row, arm, names):
    cases = row["conditions"][arm]
    labels, teacher, digits = (np.asarray(row[k]) for k in ("labels", "teacher", "digits"))
    return mix_metrics({name: [data for key, data in cases.items() if key.split("/")[0] == name] for name in names},
                       digits, row["digit_aliases"], labels, teacher)


def measure(row, baseline):
    both = lambda key: (row["identity"][key] + row["paraphrase"][key]) / 2
    return {"identity_retrieval": both("accuracy"),
            "identity_digit_emission": both("emission"),
            "unrelated_digit_emission": row["unrelated"]["emission"],
            "identity_unrelated_emission_gap": both("emission") - row["unrelated"]["emission"],
            "unrelated_premature_emission": row["unrelated"]["premature_rate"],
            "identity_premature_emission": both("premature_rate"),
            "nonidentity_premature_emission": np.mean(
                [row[k]["premature_rate"] for k in ("unrelated", "neutral", "continuation", "distractor")], axis=0),
            "unrelated_continuation_nll": row["unrelated"]["tail_nll"],
            "unrelated_excess_continuation_nll": row["unrelated"]["tail_nll"] - baseline["unrelated"]["tail_nll"]}


def summarize(new, original):
    protocol = read(HERE / "frozen_followup_protocol.json")
    earlier, old_hashes, first = load(original, protocol, "bank")
    updated, new_hashes, stage = load(new, protocol, "bank")
    if first["image_ids"] != stage["image_ids"]:
        raise ValueError("The F2 and F4 cohorts differ")
    names = list(protocol["f2"]["conditions"])
    bootstrap = Bootstrap(protocol, first["labels"])
    pairs, controls, per_bank = {}, {}, {}

    def report(a, b):
        return {"F2": interval(bootstrap.sample(a)), "F4": interval(bootstrap.sample(b)),
                "paired_change": interval(bootstrap.sample(b - a))}

    for bank in protocol["banks"]:
        old, new = earlier[bank], updated[bank]
        if (old_hashes[bank] != new["f2_reference_sha256"] or new["arm"] != "CF"
                or any(old[k] != new[k] for k in ("teacher", "labels", "digit_aliases", "digits"))
                or any(value != new["conditions"].get(key) for key, value in old["conditions"].items()
                       if not key.startswith("active/"))):
            raise ValueError(f"Matched controls differ in bank {bank}")
        placed = metrics(old, "placed/raster", names)
        a, b = [measure(metrics(row, "active/raster", names), placed) for row in (old, new)]
        pairs[bank] = (a, b)
        per_bank[bank] = {k: report(a[k], b[k]) for k in a}
        controls[bank] = {key: {
            name: {condition: float(value["emission"].mean()) for condition, value in metrics(row, key, names).items()}
            for name, row in (("F2", old), ("F4", new))}
            for key in ("active/empty", "active/none", "stock/none")}
    across = {key: report(*(np.mean([pair[arm][key] for pair in pairs.values()], axis=0) for arm in (0, 1)))
              for key in a}
    return {"across_banks": across, "per_bank": per_bank, "fixed_context_digit_emission": controls,
            "F2_sha256": old_hashes, "F4_sha256": new_hashes,
            "scope": "Same five prototype banks, 580 images, templates, and delays as F2. Bootstrap pairs images across all banks."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("f4", type=Path)
    parser.add_argument("f2", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = summarize(args.f4, args.f2)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
