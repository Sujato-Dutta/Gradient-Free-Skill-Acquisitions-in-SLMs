"""Follow up the rotary-plane edit with a query-matched additive key edit."""

import argparse
import json
from pathlib import Path

from inference import CPU_IDS, Experiment, torch

from agreement_data import blimp_prefix, controlled, syntaxgym
from fetch_assets import BLIMP, SYNTAXGYM
from mechanisms import calibration, edit
from pilot import (CONTROLLED, DEV_VERBS, TEST_VERBS, measurements, paired,
                   report_trace, retention, retention_text, write)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("results/pilot.json"))
    parser.add_argument("--output", type=Path, default=Path("results/matched_key.json"))
    args = parser.parse_args()
    prior = json.loads(args.pilot.read_text(encoding="utf-8"))
    gate = prior["selected"]["gate"]
    exp = Experiment()
    moments = calibration(exp)
    development = exp.encode(controlled("development", 48, DEV_VERBS))
    settings = []
    for rotary_only in (False, True):
        for gain in (0.4, 0.8, 1.6, 3.2):
            candidate = {"family": "shear", "layer": gate["layer"], "head": gate["head"],
                         "lag": gate["lag"], "gain": gain, "rotary_only": rotary_only}
            with edit(exp, candidate, moments) as geometry:
                margins, _ = exp.score(development)
            settings.append({"edit": candidate, "dev": measurements(development, margins), "geometry": geometry})
    selected = max(settings, key=lambda row: (row["dev"]["all_correct_within_group"],
                                               row["dev"]["attractor_conflict_accuracy"],
                                               row["dev"]["mean_margin"]))["edit"]
    print("Selected matched key edit", selected, flush=True)
    datasets = {name: exp.encode(controlled(name, 48, TEST_VERBS)) for name in CONTROLLED}
    datasets.update({f"syntaxgym/{name}": exp.encode(syntaxgym(name)) for name in SYNTAXGYM})
    datasets.update({f"blimp_prefix/{name}": exp.encode(blimp_prefix(name)) for name in BLIMP[:2]})
    report = {"cpu_ids": CPU_IDS, "selected": selected, "development_screens": settings, "datasets": {}}
    with edit(exp, selected, moments) as geometry:
        report["geometry"] = geometry
        for name, rows in datasets.items():
            scores, trace = exp.score(rows, trace=name in CONTROLLED)
            result = measurements(rows, scores) | {"margins": scores.tolist()}
            for variant in ("base", "gate"):
                margins = torch.tensor(prior["heldout"][variant]["datasets"][name]["margins"])
                result[f"paired_to_{variant}"] = paired(rows, margins, scores)
            if trace is not None:
                result["attention"] = report_trace(trace)
            report["datasets"][name] = result
        report["retention"] = retention(exp, retention_text(exp, 120))
    write(args.output, report)
    print({name: (row["correct"], row["n"]) for name, row in report["datasets"].items()}, flush=True)


if __name__ == "__main__":
    main()
