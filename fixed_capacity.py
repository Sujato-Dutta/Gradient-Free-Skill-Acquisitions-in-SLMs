"""Compile modal operations as gated affine GELU rows in unmodified GPT-NeoX blocks."""

import math

from inference import torch
from capacity_allocation import measured_joint_cost, select
from preservation import reuse, trace


def gate_install(exp, layer, rows, thresholds, writes, marker, host, method, forbidden=(),
                 expected=None, compensate=True, sharpness=20, assigned=None):
    block = exp.model.gpt_neox.layers[layer]
    norm = block.post_attention_layernorm
    entry, out = block.mlp.dense_h_to_4h, block.mlp.dense_4h_to_h
    old, _, normalized = host
    coords = (normalized - norm.bias.double()) / norm.weight.double()
    z = coords @ marker
    if expected is None:
        expected = 0.65 * math.sqrt(128 / (1 + 0.65 ** 2))
    if float(z.max()) >= expected:
        raise ValueError(f"Mode separation failed for layer {layer}")
    raw = coords @ rows.T + thresholds
    slope = max(1.25, float(((raw.max(dim=1).values + 1.2) / (expected - z)).max()) * 1.10)
    if assigned is None:
        chosen, marginal = select(old, out.weight, len(rows), method=method, forbidden=forbidden)
        measured = measured_joint_cost(old, out.weight, chosen)
        original = float(out.weight[:, chosen].double().norm())
        evidence = reuse(block, old, chosen, compensate)
    else:
        chosen = assigned
        marginal, measured, original, evidence = [], None, None, {}
    projection = (rows + slope * marker) / norm.weight.double()
    entry.weight[chosen] = (sharpness * projection).float()
    entry.bias[chosen] = (sharpness * (thresholds - slope * expected - projection @ norm.bias.double())).float()
    out.weight[:, chosen] = (writes.T / sharpness).float()
    peak = raw + slope * (z - expected)[:, None]
    return {"slots": chosen.tolist(), "analytic_cost": measured, "joint_marginal_sum": sum(marginal),
            "original_write_norm": original, "max_host_preactivation": float(peak.max() * sharpness),
            "mode_separation": float(expected - z.max()), "mode_gain": slope, "expected_marker": expected, **evidence}


def host_trace(exp, host, layer):
    return trace(exp, host, layer, read=True)


def bind_joint(exp, layer, programs, host, *, method="joint", planned_slots=None, host_activity=None):
    block = exp.model.gpt_neox.layers[layer]
    weights = block.mlp.dense_4h_to_h.weight
    activity = host_trace(exp, host, layer)[0] if host_activity is None else host_activity
    lengths = [len(program["rows"]) for program in programs]
    if planned_slots is None:
        slots, marginal = select(activity, weights, sum(lengths), method=method)
    else:
        slots, marginal = torch.as_tensor(planned_slots, dtype=torch.long), []
        if len(slots) != sum(lengths) or len(slots.unique()) != len(slots):
            raise ValueError("The planned slots must match the combined program size")
    cost = measured_joint_cost(activity, weights, slots)
    if marginal and abs(cost - sum(marginal)) > max(1e-7, 1e-6 * cost):
        raise ArithmeticError("Joint cost failed the Schur-complement identity")
    replay = [host_trace(exp, host + program["also_protect"], layer) for program in programs]
    reconstruction = reuse(block, activity, slots, compensate=True)
    bindings = []
    for program, selected, calibration in zip(programs, slots.split(lengths), replay, strict=True):
        args = {key: value for key, value in program.items() if key != "also_protect"}
        bindings.append(gate_install(exp, layer, **args, host=calibration, method="joint", assigned=selected))
    return {"joint_cost": cost, "marginal_cost": marginal, "programs": bindings, **reconstruction}
