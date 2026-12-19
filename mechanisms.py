"""Projection, rotary retiming, and a content-gated rotary score intervention."""

import math
from contextlib import contextmanager

import torch

from agreement_data import FRAMES, forms


def leading_directions(rows, rank):
    return torch.linalg.svd(rows, full_matrices=False).Vh[:rank].T.contiguous()


@torch.inference_mode()
def calibration(exp):
    """Use noun inflection/relocation contrasts and no verb or correctness target."""
    nouns = forms("calibration")
    examples, offsets = [], []
    for frame in FRAMES["calibration"]:
        for index, noun in enumerate(nouns):
            other = nouns[(index + 7) % len(nouns)][0]
            for number in range(2):
                for role in ("s", "a"):
                    words = {"s": other, "a": other, role: noun[number]}
                    sentence = frame.format(**words)
                    examples.append(sentence)
                    offsets.append(sentence.index(noun[number]) + len(noun[number]) - 1)
    data = exp.tokenizer(examples, return_offsets_mapping=True, add_special_tokens=False)
    positions = [next(i for i, (start, end) in enumerate(spans) if start <= char < end)
                 for char, spans in zip(offsets, data.offset_mapping)]
    samples = [[] for _ in exp.model.gpt_neox.layers]
    selected = [[] for _ in samples]
    final_states = [[] for _ in samples]
    for begin in range(0, len(examples), 32):
        ids = data.input_ids[begin:begin + 32]
        tokens = exp.padded(ids)
        output = exp.forward(tokens, output_hidden_states=True)
        lengths = torch.tensor(list(map(len, ids)))
        keep = torch.arange(tokens.shape[1])[None, :] < lengths[:, None]
        for layer, block in enumerate(exp.model.gpt_neox.layers):
            normalized = block.input_layernorm(output.hidden_states[layer])
            samples[layer].append(normalized[keep])
            selected[layer].append(normalized[torch.arange(len(ids)), positions[begin:begin + len(ids)]])
            final_states[layer].append(normalized[torch.arange(len(ids)), lengths - 1])
    moments = []
    for sample, noun_state, final in zip(samples, selected, final_states):
        sample = torch.cat(sample).double()
        noun_state = torch.cat(noun_state).double().reshape(len(FRAMES["calibration"]), len(nouns), 2, 2, -1)
        inflection = (noun_state[:, :, 1] - noun_state[:, :, 0]).reshape(-1, sample.shape[-1])
        role = noun_state[..., 0, :] - noun_state[..., 1, :]
        role_by_frame = role.mean(dim=(1, 2))
        mean = sample.mean(dim=0)
        centered = sample - mean
        covariance = centered.T @ centered / len(centered)
        covariance += float(covariance.trace() / len(mean)) * 0.05 * torch.eye(len(mean), dtype=torch.float64)
        moments.append({"mean": mean, "cov": covariance, "number": inflection, "role": role_by_frame,
                        "final": torch.cat(final).double()})
    return moments


def quotient(weight, bias, covariance, mean, nuisance, protected):
    constraints = torch.cat((nuisance, protected), dim=1)
    duals = torch.linalg.solve(covariance, constraints)
    target = torch.cat((weight @ nuisance, torch.zeros((weight.shape[0], protected.shape[1]), dtype=weight.dtype)), dim=1)
    correction = torch.linalg.solve(constraints.T @ duals, target.T).T @ duals.T
    edited = weight - correction
    if (edited @ nuisance).abs().max() > 1e-7:
        raise ArithmeticError("The number-contrast null constraint failed")
    if protected.numel() and ((edited - weight) @ protected).abs().max() > 1e-7:
        raise ArithmeticError("The role-preservation constraint failed")
    return edited, bias + correction @ mean


def phase_rotation(weight, bias, freqs, lag):
    rows = len(freqs)
    cos, sin = (freqs * lag).cos(), (freqs * lag).sin()
    weight, bias = weight.clone(), bias.clone()
    x, y = weight[:rows].clone(), weight[rows:2 * rows].clone()
    bx, by = bias[:rows].clone(), bias[rows:2 * rows].clone()
    weight[:rows], weight[rows:2 * rows] = cos[:, None] * x + sin[:, None] * y, -sin[:, None] * x + cos[:, None] * y
    bias[:rows], bias[rows:2 * rows] = cos * bx + sin * by, -sin * bx + cos * by
    return weight, bias


def gate_axis(stats, nuisance):
    """Dual to a structural displacement, constrained to ignore noun inflection."""
    cov, role = stats["cov"], stats["role"].mean(dim=0)
    duals = torch.linalg.solve(cov, nuisance)
    residual = role - nuisance @ torch.linalg.solve(nuisance.T @ duals, duals.T @ role)
    direction = torch.linalg.solve(cov, residual)
    return direction / torch.sqrt(direction @ cov @ direction)


def rotary_gate(weight, bias, stats, freqs, nuisance, lag, gain, axis, fixed_plane=None):
    """Replace one RoPE plane with a prespecified signed content-by-offset kernel."""
    weight, bias = weight.clone(), bias.clone()
    cov, mean = stats["cov"], stats["mean"]
    rotary = len(freqs)
    plane_energy = []
    for i in range(rotary):
        rows = [i, i + rotary]
        w = weight[:2, rows]
        second_moment = ((w @ cov) * w).sum(dim=(1, 2)) + (w @ mean + bias[:2, rows]).square().sum(dim=1)
        plane_energy.append(float(second_moment.prod()))
    # The first plane wraps within a short sentence. Choose from the three slower planes.
    plane = min(range(1, rotary), key=plane_energy.__getitem__) if fixed_plane is None else fixed_plane
    rows = [plane, plane + rotary]
    angle = float(freqs[plane] * lag)
    width = weight.shape[1]
    direction = gate_axis(stats, nuisance)
    if axis == "constant":
        direction = torch.zeros_like(direction)
    elif axis == "random":
        rng = torch.Generator().manual_seed(1202)
        direction = torch.randn(len(mean), generator=rng, dtype=torch.float64)
        direction -= torch.linalg.solve(cov, nuisance) @ torch.linalg.solve(
            nuisance.T @ torch.linalg.solve(cov, nuisance), nuisance.T @ direction,
        )
        direction /= torch.sqrt(direction @ cov @ direction)
    magnitude = math.sqrt(abs(gain) * math.sqrt(width))
    weight[:2, rows] = 0
    bias[0, rows] = torch.tensor([math.cos(angle), -math.sin(angle)], dtype=bias.dtype) * magnitude
    weight[1, plane] = direction * math.copysign(magnitude, gain)
    bias[1, rows] = 0
    bias[1, plane] = -weight[1, plane] @ mean + (math.copysign(magnitude, gain) if axis == "constant" else 0)
    return weight, bias, plane, plane_energy


def rotary_matrix(freqs, lag, width):
    size = len(freqs)
    rotation = torch.eye(width, dtype=freqs.dtype)
    cos, sin = (freqs * lag).cos(), (freqs * lag).sin()
    index = torch.arange(size)
    rotation[index, index] = rotation[index + size, index + size] = cos
    rotation[index, index + size], rotation[index + size, index] = -sin, sin
    return rotation


def match_query(weight, bias, stats, freqs, nuisance, candidate):
    """Add a structural log-odds term whose gain follows the native query."""
    width = weight.shape[1]
    query, query_bias = weight[0], bias[0]
    mean_q = query @ stats["mean"] + query_bias
    cov_q = query @ stats["cov"] @ query.T + torch.outer(mean_q, mean_q)
    mean_readout = query @ stats["final"].mean(dim=0) + query_bias
    target = rotary_matrix(freqs, candidate["lag"], width) @ mean_readout
    background = torch.zeros_like(cov_q)
    for lag in range(13):
        rotation = rotary_matrix(freqs, lag, width)
        background += rotation @ cov_q @ rotation.T / 13
    size = 2 * len(freqs) if candidate.get("rotary_only", False) else width
    target = target[:size]
    background = background[:size, :size]
    background += float(background.trace() / size) * 0.05 * torch.eye(size, dtype=weight.dtype)
    direction = torch.linalg.solve(background, target)
    amplitude = torch.zeros(width, dtype=weight.dtype)
    amplitude[:size] = direction / (target @ direction)
    role = gate_axis(stats, nuisance)
    delta_key = math.sqrt(width) * candidate["gain"] * torch.outer(amplitude, role)
    weight[1] += delta_key
    bias[1] -= delta_key @ stats["mean"]
    return weight, bias, float(amplitude[:size] @ background @ amplitude[:size])


@contextmanager
def edit(exp, candidate, moments):
    if candidate["family"] == "base":
        yield {}
        return
    layer, head = candidate["layer"], candidate["head"]
    model = exp.model
    projection = model.gpt_neox.layers[layer].attention.query_key_value
    heads = model.config.num_attention_heads
    width = model.config.hidden_size // heads
    weight = projection.weight.view(heads, 3, width, -1)[head]
    bias = projection.bias.view(heads, 3, width)[head]
    original_w, original_b = weight.clone(), bias.clone()
    w, b = weight.double(), bias.double()
    stats = moments[layer]
    freqs = model.gpt_neox.rotary_emb.inv_freq.double()
    diagnostics = {}
    family = candidate["family"]
    if family == "quotient":
        rank = candidate["rank"]
        direction = leading_directions(stats["number"], rank)
        if candidate.get("random", False):
            rng = torch.Generator().manual_seed(candidate.get("seed", 1903))
            direction = torch.linalg.qr(torch.randn(direction.shape, generator=rng, dtype=direction.dtype)).Q
        protected = leading_directions(stats["role"], 2) if candidate.get("protected", True) else direction[:, :0]
        covariance = stats["cov"] if not candidate.get("euclidean", False) else torch.eye(w.shape[-1], dtype=w.dtype)
        for branch in candidate.get("branches", (1,)):
            w[branch], b[branch] = quotient(w[branch], b[branch], covariance, stats["mean"], direction, protected)
    elif family == "phase":
        w[0], b[0] = phase_rotation(w[0], b[0], freqs, candidate["lag"])
    elif family == "gate":
        direction = leading_directions(stats["number"], candidate.get("rank", 4))
        w, b, plane, energy = rotary_gate(w, b, stats, freqs, direction, candidate["lag"],
                                        candidate["gain"], candidate.get("axis", "role"), candidate.get("plane"))
        diagnostics.update(plane=plane, rotary_frequency=float(freqs[plane]), native_plane_energy=energy)
    elif family == "shear":
        direction = leading_directions(stats["number"], 4)
        w, b, interference = match_query(w, b, stats, freqs, direction, candidate)
        diagnostics["background_unit_gain_second_moment"] = interference
    else:
        raise ValueError(family)
    if not torch.equal(w[2], original_w[2].double()) or not torch.equal(b[2], original_b[2].double()):
        raise AssertionError("Value projection must be exactly preserved")
    change = w - original_w
    diagnostics.update(
        parameter_l2=float(torch.sqrt(change.square().sum() + (b - original_b).square().sum())),
        relative_weight_l2=float(change.norm() / original_w.norm()),
        calibration_linear_distortion=float(((change @ stats["cov"]) * change).sum()),
    )
    weight.copy_(w)
    bias.copy_(b)
    try:
        yield diagnostics
    finally:
        weight.copy_(original_w)
        bias.copy_(original_b)
