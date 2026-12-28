"""Register a development-selected selective comparison for E5 and E8."""

import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).parent
SELECTIVE = ("selective_V", "selective_QV", "selective_QKV")


def select(records, bank):
    design = HERE / "e7_design.json"
    config = json.loads(design.read_bytes())
    expected = hashlib.sha256(design.read_bytes()).hexdigest()
    methods = {}
    for method in SELECTIVE:
        trials = []
        for seed in config["seeds"]:
            stem = records / f"e7_{bank}_{method}_{seed}"
            row_path = stem.with_suffix(".json")
            row = json.loads(row_path.read_bytes())
            if row["design_sha256"] != expected or (row["bank"], row["method"], row["seed"]) != (bank, method, seed):
                raise ValueError(f"Unexpected development record in {row_path}")
            checkpoint = stem.with_suffix(".pt")
            info = row["chosen"]
            # Ranking uses scores from the registered development prompt and raster
            # families. Corpus retention and held-out E5 outcomes are excluded.
            trials.append({"seed": seed, "retrieval": info["retrieval"], "excess_nll": info["excess_nll"],
                           "edited_parameters": row["eligible_parameter_count"], "checkpoint": checkpoint.name,
                           "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
        methods[method] = trials
    comparison = {}
    for method, trials in methods.items():
        comparison[method] = {
            "seed_mean_retrieval": sum(r["retrieval"] for r in trials) / len(trials),
            "seed_mean_excess_nll": sum(r["excess_nll"] for r in trials) / len(trials),
            "first_seed": trials[0],
            "all_seeds": trials,
        }

    def rank(method):
        row = comparison[method]
        ret, nll = row["seed_mean_retrieval"], row["seed_mean_excess_nll"]
        quality = (0, nll, -ret) if ret >= .5 else (1, -ret, nll)
        return quality + (row["first_seed"]["edited_parameters"], method)

    winner = min(comparison, key=rank)
    return {"bank": bank, "design_sha256": expected, "chosen_method": winner,
            "chosen_checkpoint": comparison[winner]["first_seed"],
            "rule": "Rank the method by the registered E7 development objective averaged over the three fixed seeds. "
                    "Use the first predesignated seed for the single-checkpoint causal comparison, and evaluate all "
                    "seeds for the full E7 performance comparison.",
            "methods": comparison}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    cli.add_argument("bank")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    report = select(args.records, args.bank)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
