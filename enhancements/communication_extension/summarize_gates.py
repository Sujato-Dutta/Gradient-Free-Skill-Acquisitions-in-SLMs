"""Audit E1 results and apply the preregistered E2 and E3 progression gates."""

import argparse
from pathlib import Path

from cpu_frozen_followup import write
from e3_accessibility import PROTOCOL, load_design
from multimodal_hosts import read
from replication_inventory import digest


def summarize_e1(folder, protocol):
    records = {}
    for host in protocol["E1"]["hosts"]:
        records[host] = {}
        for bank in protocol["E1"]["banks"]:
            path = folder / f"e1_{host}_{bank}.json"
            if not path.is_file():
                continue
            raw = read(path)
            if raw["hashes"]["protocol"] != digest(PROTOCOL) or raw["host"] != host or raw["bank"] != bank:
                raise ValueError("Unexpected E1 input record")
            row = raw["heads"][str(raw["registered_head"])]
            records[host][bank] = {
                "record_sha256": digest(path), "head": raw["registered_head"],
                "write_entropy_rank": raw["write_spectrum"]["entropy_rank"],
                "vote_entropy_rank": raw["vote_spectrum"]["entropy_rank"],
                "native_mass_by_delay": row["native_mass_by_delay"],
                "projection_loss": row["output_projection_loss"],
                "value_fit_loss": row["heldout_value_fit_loss"],
                "end_to_end_loss": row["heldout_end_to_end_loss"],
                "by_delay": {name: row[name]["accuracy_by_delay"] for name in (
                    "native_mass_value_oracle", "forced_native_attention", "forced_attention_with_value_oracle")},
                "placement_accuracy": raw["baseline"]["native"]["accuracy"],
                "permanent_accuracy": row["permanent"]["accuracy"],
                "historical_exact": row["permanent"]["historical_replay"]["exact_tokens"],
                "historical_record_correct": row["permanent"]["historical_replay"]["archived_correct"],
                "historical_replay_accuracy": row["permanent"]["historical_replay"]["accuracy"],
            }
    return records


def summarize_e2(folder, protocol):
    present = {}
    for bank in protocol["E1"]["banks"]:
        check = folder / f"e2_{bank}.json"
        if check.is_file():
            rec = read(check)
            if rec["bank"] != bank or rec["hashes"]["protocol"] != digest(PROTOCOL):
                raise ValueError("Unexpected E2 record")
            present[bank] = rec
    if len(present) != len(protocol["E1"]["banks"]):
        return {"completed_banks": list(present), "ready": False}

    def setting(row):
        return row["count"], row["mode"], row["gain"]

    keyed = [{setting(r): r for r in rec["trials"]} for rec in present.values()]
    shared = set.intersection(*(set(c) for c in keyed))
    eligible = [s for s in shared if all(k[s]["first_failed"] is None for k in keyed)]
    rank = {"joint": 0, "independent": 1, "joint_random": 2}
    winner = min(eligible, key=lambda s: (-min(k[s]["accuracy"] for k in keyed), s[0], s[2], rank[s[1]]), default=None)
    return {"completed_banks": list(present), "ready": True, "shared_trials": len(shared),
            "both_bank_candidate": winner, "selection_accuracy": [k[winner]["accuracy"] for k in keyed] if winner else None,
            "decision": "Eligible for independent confirmation" if winner else "BabyLlama development gate missed"}


def summarize_e3(folder, protocol):
    all_banks, outcomes = protocol["E3"]["banks"], {}
    completed = []
    for bank in all_banks:
        path = folder / f"e3_{bank}.json"
        if not path.is_file():
            continue
        raw = read(path)
        if raw["bank"] != bank or raw["hashes"]["protocol"] != digest(PROTOCOL):
            raise ValueError("Unexpected E3 input record")
        completed.append(bank)
        for view, val in raw["classifications"].items():
            metrics = raw["metrics"][view]
            architecture_local = not view.startswith("random_")
            outcomes.setdefault(view, {})[bank] = {
                "ba": val["balanced_accuracy"], "auroc": val["auroc"],
                "ba_vs_single_head": val["accuracy_change_vs_single_head"],
                "retrieval": metrics["identity_accuracy"]["point"], "nll": metrics["excess_tail_nll"]["point"],
                "qualifies": architecture_local and val["auroc"] >= .80 and val["balanced_accuracy"]["point"] >= .70
                and val["accuracy_change_vs_single_head"]["ci95"][0] > 0 and metrics["identity_accuracy"]["point"] >= .50
                and metrics["excess_tail_nll"]["point"] < raw["metrics"]["unsuppressed"]["excess_tail_nll"]["point"],
            }
    winners = [view for view, banks in outcomes.items() if sum(r["qualifies"] for r in banks.values()) >= 4]
    ready = len(completed) == len(all_banks)
    return {"completed_banks": completed, "ready": ready, "qualified_representations": winners if ready else None, "outcomes": outcomes}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    protocol, _ = load_design()
    write(args.output, {"E1": summarize_e1(args.folder, protocol), "E2": summarize_e2(args.folder, protocol),
                        "E3": summarize_e3(args.folder, protocol)})
