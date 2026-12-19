"""Check natural-language transfer and reuse the scoped-count compiler with a new predicate."""

import csv
import json
from pathlib import Path

from inference import CPU_IDS, Experiment, torch

from fetch_assets import ASSETS
from pilot import write
from scope_circuit import RESULT, Circuit, carrier_basis
from scope_compact import Compact
from scope_data import Query
from scope_pilot import Scorer, summarize


def scone():
    datasets = {}
    for path in sorted((ASSETS / "scope/scone").glob("*.csv")):
        rows = []
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for index, item in enumerate(csv.DictReader(stream)):
                suffix = "_edited" if item.get("sentence1_edited") else ""
                premise = item[f"sentence1{suffix}"].rstrip(".")
                hypothesis = item[f"sentence2{suffix}"].rstrip(".")
                readable = (f"Premise: {premise}. Hypothesis: {hypothesis}. "
                            "The premise entails the hypothesis. Answer True or False.")
                rows.append(Query("", readable, item[f"gold_label{suffix}"] == "entailment", f"{path.stem}:{index}", 0, marked=False))
        datasets[path.stem] = rows
    return datasets


def modular_examples():
    return [Query(f"An earlier flag had the unrelated expression {'not ' * outside}True.",
                  "not " * count + "True", count % 3 == 0, f"mod3:{count}:{outside}", count, outside)
            for count in range(16) for outside in (0, 1, 2, 3, 6, 7, 10, 11)]


@torch.inference_mode()
def main():
    exp = Experiment()
    model = exp.model
    scorer = Scorer(exp)
    basis, _ = carrier_basis(exp)
    weights = {name: item.clone() for name, item in model.state_dict().items()}
    compact = json.loads(Path("results/scope/compact.json").read_text(encoding="utf-8"))
    gain = compact["variants"]["unguarded"]["selected_gain"]
    public = scone()
    private = modular_examples()
    output = {"cpu_ids": CPU_IDS, "natural_benchmark": {}, "mod3": {},
              "natural_assets": json.loads((ASSETS / "scope/scone/manifest.json").read_text(encoding="utf-8"))}
    for variant in ("native", "compact"):
        model.load_state_dict(weights)
        if variant == "compact":
            Compact(exp, basis).install_compact(gain, "unguarded")
        output["natural_benchmark"][variant] = {}
        for name, rows in public.items():
            odds, top, _ = scorer.score(rows)
            output["natural_benchmark"][variant][name] = summarize(rows, odds, top)
        print(variant, {name: (row["correct"], row["n"]) for name, row in output["natural_benchmark"][variant].items()}, flush=True)
    for variant in ("native", "compiled_mod3"):
        model.load_state_dict(weights)
        if variant == "compiled_mod3":
            values = [1.0 if count % 3 == 0 else -1.0 for count in range(17)]
            Circuit(exp, basis).install("scope_then_parity", 12, values=values)
        odds, top, trace = scorer.score(private, basis=basis)
        output["mod3"][variant] = summarize(private, odds, top)
        if variant != "native":
            target = torch.tensor([row.truth for row in private])
            output["mod3"][variant]["internal_sign_correct"] = int(((trace[5][:, RESULT] > 0) == target).sum())
        print(variant, output["mod3"][variant]["correct"], len(private), flush=True)
    write(Path("results/scope/transfer.json"), output)


if __name__ == "__main__":
    main()
