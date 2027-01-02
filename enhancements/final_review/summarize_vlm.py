"""Compute digit-stratified paired intervals from the native VLM pilot."""

import argparse
import json
from pathlib import Path

import numpy as np

from reanalyze import image_weights, interval, read


def estimates(rows, layer, relevant_prompts, truth):
    unrelated = [r for r in rows if r["prompt"] >= relevant_prompts]
    rel = [r for r in rows if r["prompt"] < relevant_prompts]
    ids = sorted({r["id"] for r in rows})
    labels = {r["id"]: r["label"] for r in rows}
    weights = image_weights(np.array([labels[i] for i in ids]))

    def by_image(group, fn):
        totals = {i: [] for i in ids}
        for r in group:
            totals[r["id"]].append(fn(r))
        return np.array([np.mean(totals[i]) for i in ids], dtype=float)

    native_rel = by_image(rel, lambda r: r["native"] == str(r["label"]))
    native_unrel = by_image(unrelated, lambda r: r["native"] == truth[r["prompt"]-relevant_prompts])
    stats = {"native_relevant_accuracy": interval(native_rel, weights),
             "native_unrelated_accuracy": interval(native_unrel, weights), "arms": {}, "contrasts": {}}
    vectors = {}
    for arm in ("different", "same", "random"):
        def fld(r, field):
            return r["layers"][str(layer)][arm][field]

        vectors[arm] = {
            "donor_follow": by_image(rel, lambda r: fld(r, "top") == str(r["target_donor"])),
            "relevant_answer_js": by_image(rel, lambda r: fld(r, "js")),
            "irrelevant_answer_js": by_image(unrelated, lambda r: fld(r, "js")),
            "irrelevant_exact_change": by_image(
                unrelated, lambda r: (float(fld(r, "top") == truth[r["prompt"]-relevant_prompts])
                                      - float(r["native"] == truth[r["prompt"]-relevant_prompts]))
            ),
        }
        stats["arms"][arm] = {key: interval(v, weights) for key, v in vectors[arm].items()}
        stats["arms"][arm]["js_selectivity"] = interval(
            vectors[arm]["relevant_answer_js"] - vectors[arm]["irrelevant_answer_js"], weights
        )
    for control in ("same", "random"):
        stats["contrasts"][f"donor_follow_minus_{control}"] = interval(
            vectors["different"]["donor_follow"] - vectors[control]["donor_follow"], weights
        )
    return stats


def summarize(record):
    stats = {"eligible": record["eligible"], "selected_layer": record["selected_layer"], "development": {}}
    for layer in record["development"]:
        stats["development"][layer] = estimates(record["development_rows"], layer, 1, ("green",))
    if record["eligible"]:
        stats["heldout"] = estimates(record["test_rows"], record["selected_layer"], 2, ("cow", "yellow"))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(summarize(read(args.record)), stream, indent=2, allow_nan=False)
        stream.write("\n")
