"""Apply the frozen common-bank decision rule to the complete 36-row screen."""

import argparse
from itertools import product
import json
from pathlib import Path

from summarize_low_gain import HERE, digest, read


def summarize(folder):
    protocol_path = HERE / "class_transport_protocol.json"
    protocol = read(protocol_path)
    candidates = []
    for arm, alpha in product(protocol["calibrations"], protocol["alphas"]):
        bank_rows = {}
        for bank in protocol["banks"]:
            path = folder / f"{bank}-{arm}-{alpha:g}.json"
            record = read(path)
            if (record["bank"], record["calibration"], record["alpha"]) != (bank, arm, alpha):
                raise ValueError(f"Wrong configuration in {path}")
            if record["protocol_sha256"] != digest(protocol_path) or record["execution"]["intra_op"] != 2:
                raise ValueError(f"Protocol or thread-count mismatch in {path}")
            if [row["gain"] for row in record["trials"]] != protocol["gains"]:
                raise ValueError(f"Incomplete gain sweep in {path}")
            bank_rows[bank] = (path, record)
        for index, gain in enumerate(protocol["gains"]):
            banks = {}
            for bank, (path, record) in bank_rows.items():
                row = record["trials"][index]
                v = row["causal"]["shifts"]
                if row["passed"] != all(row["checks"].values()):
                    raise ValueError(f"Inconsistent decision in {path}")
                banks[bank] = {"sha256": digest(path), "accuracy": row["accuracy"], "passed": row["passed"],
                               "shuffled_gap": row["shuffled_gap"], "checks": row["checks"],
                               "following": {shift: report["following"] for shift, report in v.items()},
                               "digit_write_removal": row["causal"]["removal_loss"], "local_loss": row["local_loss"],
                               "retention": row["retention"]}
            candidates.append({"calibration": arm, "alpha": alpha, "gain": gain, "banks": banks,
                               "passed": all(row["passed"] for row in banks.values())})

    def rank(row):
        banks = row["banks"].values()
        worst_follow = min(r["following"][str(shift)]["point"] or 0
                           for r in banks for shift in protocol["primary_shifts"])
        worst_accuracy = min(r["accuracy"] for r in banks)
        return worst_follow, worst_accuracy, -row["gain"], -row["alpha"], row["calibration"] == "identity"

    passed = [row for row in candidates if row["passed"]]
    return {"protocol_sha256": digest(protocol_path), "selected": max(passed, key=rank, default=None),
            "best_following_without_gate": max(candidates, key=rank), "candidate_pairs": candidates,
            "n_configurations": len(candidates) * len(protocol["banks"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = summarize(args.folder)
    with (args.folder / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Configurations:", result["n_configurations"], "shared gate passed:", result["selected"] is not None)
