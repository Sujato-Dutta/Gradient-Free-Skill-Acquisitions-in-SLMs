"""Paired padding contrasts and exact accounting from the frozen sources."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
FILES = Path("results/multimodal")
PLAN = ROOT / "reviewer_protocol.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summary(values, seed, samples):
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), (samples, len(values)))].mean(1)
    return {"n": len(values), "delta": float(values.mean()), "ci95": np.quantile(draws,[.025,.975]).tolist()}


def paired_padding(protocol):
    outcomes = {}
    metadata = read(FILES/"robustness/visual_protocol.json")
    seed, n = protocol["seed"], protocol["samples"]
    for model in ("pythia","tinystories","babyllama"):
        path = FILES/"robustness"/model/"visual.json"
        study = read(path)["scores"]
        hosts = {}
        for task in ("apparel", "digit"):
            conditions = ("clean","padded_clean","padded_right1","padded_down1")
            arms = ("joint","frequency_only_same_slots","shared_features_muted")
            estimated = {}
            for metric in ("greedy","choice"):
                predictions = {method: np.array([study[method][task][cond][metric]["per_item"]
                                                 for cond in conditions], dtype=np.float64) for method in arms}
                count = len(metadata["ids"][task])
                assert all(x.shape == (len(conditions),count) for x in predictions.values())
                arm_contrasts = {}
                for control in arms[1:]:
                    diff = predictions["joint"] - predictions[control]
                    data = {label: summary(row, seed, n) for label,row in zip(conditions, diff, strict=True)}
                    data["padded_minus_clean_interaction"] = summary(diff[1]-diff[0], seed, n)
                    data["shift_minus_padding_interaction"] = summary((diff[2]+diff[3])/2-diff[1], seed, n)
                    arm_contrasts[control] = data
                estimated[metric] = arm_contrasts
            hosts[task] = estimated
        outcomes[model] = {"source_sha256": sha(path), "tests": hosts}
    return outcomes


def element_count(value):
    if value is None:
        return 0
    if isinstance(value, (int,float)):
        return 1
    if isinstance(value, list):
        return sum(element_count(v) for v in value)
    if isinstance(value, dict):
        return sum(element_count(v) for v in value.values())
    raise TypeError(type(value).__name__)


def storage_and_provenance():
    reports = {}
    for model in ("pythia","gptbert","tinystories","babyllama"):
        path = FILES/model/"layout.json"
        layout = read(path)
        vocab = element_count(layout["vocab"])
        floats = sum(element_count(v) for k,v in layout.items() if k != "vocab")
        d = len(layout["map"])
        reports[model] = {"json_bytes": path.stat().st_size, "sha256": sha(path), "coordinates_and_scales": floats,
                          "token_ids_evaluation_only": vocab,
                          "packing_values_f64_bytes": floats*8, "packing_values_f32_bytes": floats*4,
                          "packing_f64_plus_evaluation_ids_i32": floats*8+vocab*4,
                          "packing_f64_plus_evaluation_ids_i64": floats*8+vocab*8,
                          "packing_f32_plus_evaluation_ids_i32": floats*4+vocab*4,
                          "transient_output_f32_bytes_per_raster": d*4}
    protocols = ("protocol.json","protocol_v2.json","gum_protocol.json","robustness/visual_protocol.json",
                 "arr_followup/protocol.json","gptbert/centered_lowering_protocol.json")
    return {"sidecar":reports, "frozen_protocols_sha256": {key:sha(FILES/key) for key in protocols},
            "portability_snapshot_experimental_only_bytes": Path("assets/replication/arr_followup/circuit_basis.pt").stat().st_size}


if __name__ == "__main__":
    protocol = read(PLAN)
    result = {"reviewer_protocol_sha256": sha(PLAN), "paired_padding": paired_padding(protocol["padding"]),
              "accounting": storage_and_provenance()}
    with (ROOT/"offline_audit.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
