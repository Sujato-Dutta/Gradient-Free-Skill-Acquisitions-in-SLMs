"""Summarize absolute and paired E5 metrics on frozen competence subsets."""

import argparse
import json
from pathlib import Path

import numpy as np

from e6_summary import PROTOCOL, divide, read, summary, weights


METRICS = ("first_gold_correct", "all_gold_correct", "digit_emission", "nll", "kl")
CONTEXTS = ("direct", "indirect", "factual", "story", "ignore", "distractor")


def family_groups(rows, category):
    chosen = [key for key in rows if key.startswith(category + "/")]
    families = sorted({int(key.split("/")[1]) for key in chosen})
    return [[key for key in chosen if int(key.split("/")[1]) == family] for family in families]


def measure(records, base, input_kind, category, subset, bootstrap, *, family_seed_offset=0):
    baseline = base["results"]["raster" if input_kind == "raster" else input_kind]
    families = family_groups(baseline, category)
    ids = np.array(base["image_ids"] if input_kind == "raster" else [0])
    rng = np.random.default_rng(bootstrap["seed"])
    draws = bootstrap["draws"]
    labels = np.array(base["labels"] if input_kind == "raster" else [0])
    wi = weights(rng, draws, [np.flatnonzero(labels == digit) for digit in np.unique(labels)])
    family_rng = np.random.default_rng(bootstrap["seed"] + family_seed_offset) if family_seed_offset else rng
    wf = weights(family_rng, draws, [np.arange(len(families))])
    selected = {}
    for family in families:
        for key in family:
            selected[key] = (np.ones(len(ids), dtype=bool) if subset == "full" else
                             np.isin(ids, base["frozen_subsets"][subset][key]))

    def moments(rows, metric, compare=None):
        numerator, denominator = [], []
        for family in families:
            total = np.zeros(len(ids))
            count = np.zeros(len(ids))
            for key in family:
                val = np.asarray(rows[key][metric], dtype=float)
                if not val.size:
                    return None
                if compare is not None:
                    val = val - np.asarray(compare[key][metric], dtype=float)
                scale = rows[key]["scored_tokens"] if metric in ("nll", "kl") else 1
                include = selected[key] * scale
                total += include * val
                count += include
            numerator.append(total)
            denominator.append(count)
        return divide(np.einsum("bi,bi->b", wf @ numerator, wi), np.einsum("bi,bi->b", wf @ denominator, wi))

    outcomes = {}
    for arm, record in records.items():
        if input_kind not in record["results"]:
            continue
        rows = record["results"][input_kind]
        if list(rows) != list(baseline):
            raise ValueError(f"Template order changed in {arm} and {input_kind}")
        metrics = {name: val for name in METRICS if (val := moments(rows, name)) is not None}
        if arm not in ("stock", "placement"):
            contrast = moments(rows, "nll", baseline)
            if contrast is not None:
                metrics["excess_nll"] = contrast
        outcomes[arm] = metrics
    support = {"trials": sum(int(mask.sum()) for mask in selected.values()), "templates": len(families),
               "total_trials": len(selected) * len(ids)}
    return outcomes, support


def summarize(folder):
    protocol = read(PROTOCOL)
    output = {}
    for domain in ("optdigits", "mnist"):
        banks = {}
        for bank in protocol["banks"]:
            suffix = f"e5extra_{bank}_{domain}_"
            paths = sorted(folder.glob(suffix + "*.json"))
            records = {path.stem.removeprefix(suffix): read(path) for path in paths}
            if "placement" not in records:
                continue
            base = records["placement"]
            for arm, record in records.items():
                if any(record[key] != base[key] for key in ("manifest_sha256", "checkpoint", "image_ids", "labels")):
                    raise ValueError(f"Different split or checkpoint in {bank}, {domain}, {arm}")
                if record["bank"] != bank or record["domain"] != domain:
                    raise ValueError("A record is in the wrong evaluation cell")
            banks[bank] = records
        if not banks:
            continue
        panels = {}
        for input_kind in ("raster", "marker", "none"):
            for category in CONTEXTS:
                subsets = ["full"]
                if input_kind == "raster" and category not in ("direct", "indirect"):
                    subsets.append("competent")
                    if category == "story":
                        subsets.append("story_top_quartile")
                for subset in subsets:
                    per_bank = {}
                    support = {}
                    for bank, records in banks.items():
                        per_bank[bank], support[bank] = measure(records, records["placement"], input_kind, category,
                                                                subset, protocol["bootstrap"])
                    common = set.intersection(*(set(record) for record in per_bank.values()))
                    aggregate = {}
                    for arm in sorted(common):
                        aggregate[arm] = {}
                        all_metrics = set.intersection(*(set(row[arm]) for row in per_bank.values()))
                        for metric in sorted(all_metrics):
                            aggregate[arm][metric] = summary(np.mean([row[arm][metric] for row in per_bank.values()], axis=0))
                    panels[f"{input_kind}/{category}/{subset}"] = {
                        "support": support, "fixed_bank_mean": aggregate,
                        "per_bank": {bank: {arm: {k: summary(v) for k, v in metrics.items()}
                                            for arm, metrics in arms.items()} for bank, arms in per_bank.items()},
                    }
        output[domain] = {"included_banks": sorted(banks), "panels": panels}
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data = summarize(args.records)
    if not data:
        raise SystemExit("No completed placement records found")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
