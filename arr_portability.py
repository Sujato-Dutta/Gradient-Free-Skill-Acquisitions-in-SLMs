"""Preserve the frozen circuit and carrier when moving the ARR runs to Linux."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from inference import torch
from geometric_vision import GeometricVision
from multimodal_data import garment_cohorts
from multimodal_hosts import OUT, read
from multimodal_study import Experiments
from replication_core import Port
from replication_programs import Programs
from validation_extensions import DotProduct


BLUEPRINT = Path("assets/replication/arr_followup/circuit_basis.pt")
VISION = ("pixels", "mode", "edge_wires", "haar", "literal", "sigma", "lexical")
NUMERIC = ("coords", "witness", "mode")


def export():
    if BLUEPRINT.exists():
        return
    source = Programs()
    state = {key: getattr(source, key) for key in ("basis", "training", "labels", "spec", "dot_layers")}
    state["vision"] = {key: getattr(source.vision, key) for key in VISION}
    state["dot"] = {key: getattr(source.dot, key) for key in NUMERIC}
    state["directions"] = source.scope.directions
    torch.save(state, BLUEPRINT)


def build_tasks(host, calibration):
    state = torch.load(BLUEPRINT, map_location="cpu", weights_only=True)
    vision = object.__new__(GeometricVision)
    vars(vision).update(state.pop("vision"))
    dot = object.__new__(DotProduct)
    vars(dot).update(state.pop("dot"))
    source = SimpleNamespace(**state, vision=vision, dot=dot, scope=SimpleNamespace(directions=state["directions"]))
    layout = read(OUT / host.name / "layout.json")
    port = object.__new__(Port)
    port.host = host
    port.map = torch.tensor(layout["map"], dtype=torch.float64)
    port.scale = layout["input_scale"]
    port.homogeneous_scale = layout["homogeneous_scale"]
    axis = layout["homogeneous_axis"]
    port.homogeneous = torch.tensor(axis, dtype=torch.float64) if axis is not None else None
    port.factor = (host.width / (128 * (1 + port.homogeneous_scale**2)))**0.5
    with patch("multimodal_study.Programs", return_value=source), patch("multimodal_study.Port", return_value=port):
        task = Experiments(host, calibration, garment_cohorts())
    if task.layout() != layout:
        raise ValueError(f"Portable source and carrier fail the layout replay on {host.name}")
    return task


if __name__ == "__main__":
    export()
