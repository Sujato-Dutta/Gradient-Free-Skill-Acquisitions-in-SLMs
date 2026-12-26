"""Consolidate complete gradient comparisons or five-bank confirmation records."""

import argparse
import json
from pathlib import Path
from statistics import mean

from summarize_low_gain import HERE, digest, read


def summarize_gradient(folder, decision):
    protocol = HERE / "gradient_transport_protocol.json"
    p = read(protocol)
    selection = read(decision)
    objective = "original D2" if selection["selected"] is None else "E2"
    result = {}
    for bank in p["banks"]:
        rows = {}
        for arm in ("analytical", "cold", "warm"):
            suffixes = ["analytical"] if arm == "analytical" else [f"{arm}-{seed}" for seed in p["seeds"]]
            measures = []
            for name in suffixes:
                path = folder / f"{bank}-{name}.json"
                record = read(path)
                if (record["bank"] != bank or record["arm"] != arm
                        or record["construction_protocol"] != objective or record["decision_sha256"] != digest(decision)
                        or record["protocol_sha256"] != digest(protocol)):
                    raise ValueError(f"Gradient provenance mismatch in {path}")
                row = record["result"]
                measures.append({"seed": record["seed"] if arm != "analytical" else None,
                                 "fit_seconds": record["fit_wall_seconds"], "retrieval": row["accuracy"],
                                 "shuffled_gap": row["shuffled_gap"], "local_change": {k: -v for k, v in row["local_loss"].items()},
                                 "permutation_following": {s: r["following"] for s, r in row["causal"]["shifts"].items()},
                                 "retention": row["retention"], "passed": row["passed"], "checks": row["checks"],
                                 "objective_at_analytical": record["objective_at_analytical"],
                                 "selected_optimizer_trial": record["selected_optimizer_trial"], "sha256": digest(path)})
            rows[arm] = {"failures": sum(not row["passed"] for row in measures),
                         "mean_retrieval": mean(row["retrieval"] for row in measures),
                         "mean_fit_seconds": mean(row["fit_seconds"] for row in measures), "runs": measures}
        result[bank] = rows
    return {"comparison_objective": objective, "banks": result}


def summarize_confirmation(folder, decision):
    protocol = HERE / "confirmation_followup_protocol.json"
    p = read(protocol)
    selected = read(decision)["selected"]
    route = "route_b" if selected is None else "route_a"
    result = {}
    for bank in p["banks"]:
        path = folder / f"{bank}.json"
        row = read(path)
        if (row["bank"] != bank or row["route"] != route or row["decision_sha256"] != digest(decision)
                or row["protocol_sha256"] != digest(protocol) or row["manifest_sha256"] != p["manifest_sha256"]
                or row["images"] != 580 or row["execution"]["intra_op"] != 2
                or row["passed"] != all(row["criteria"].values())):
            raise ValueError(f"Confirmation provenance mismatch in {path}")
        row.pop("token_ids")
        for shift in row["causal_shifts"].values():
            del shift["top_ids"], shift["verified"]
        result[bank] = row | {"record_sha256": digest(path)}
    return {"route": route, "passed_all_banks": all(r["passed"] for r in result.values()), "banks": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("gradient", "confirmation"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("decision", type=Path)
    args = parser.parse_args()
    summarize = summarize_gradient if args.kind == "gradient" else summarize_confirmation
    output = args.folder / "summary.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(summarize(args.folder, args.decision), stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(output)
