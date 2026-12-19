"""Closed-form reuse and two-sided response preservation for existing MLP slots."""

from inference import torch


def sequence_batches(exp, texts, batch_size=12):
    rows = exp.tokenizer(texts, add_special_tokens=False).input_ids
    batches = []
    for offset in range(0, len(rows), batch_size):
        section = [row[:160] for row in rows[offset:offset + batch_size]]
        tokens = exp.padded(section)
        mask = torch.arange(tokens.shape[1])[None] < torch.tensor(list(map(len, section)))[:, None]
        batches.append(({"input_ids": tokens}, mask))
    return batches


def image_batches(images, batch_size=20):
    return [({"inputs_embeds": images[i:i + batch_size]}, torch.ones(images[i:i + batch_size].shape[:2], dtype=torch.bool))
            for i in range(0, len(images), batch_size)]


@torch.inference_mode()
def trace(exp, batches, layer, read=False):
    """Offline instrumentation. The exported model has no hooks."""
    features, residuals, inputs = [], [], []
    network = exp.model.gpt_neox
    block = network.layers[layer]
    active = None

    def input_hook(_module, args):
        features.append(args[0][active].double())

    def block_hook(_module, _args, values):
        state = values[0] if isinstance(values, tuple) else values
        residuals.append(state[active].double())

    def read_hook(_module, args):
        inputs.append(args[0][active].double())

    handles = [block.mlp.dense_4h_to_h.register_forward_pre_hook(input_hook), block.register_forward_hook(block_hook)]
    if read:
        handles.append(block.mlp.dense_h_to_4h.register_forward_pre_hook(read_hook))
    try:
        for kwargs, active in batches:
            network(**kwargs, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return torch.cat(features), torch.cat(residuals), torch.cat(inputs) if read else None


def covariance(matrix):
    return matrix.T @ matrix / len(matrix)


def ridge(matrix, coefficient):
    diagonal = float(matrix.trace() / len(matrix))
    return matrix + torch.eye(len(matrix), dtype=matrix.dtype) * max(diagonal * coefficient, 1e-12)


def allocation(activation, weights, count, *, method="conditional", forbidden=()):
    second = covariance(activation - activation.mean(dim=0))
    if method == "conditional":
        innovation = torch.linalg.inv(ridge(second, 1e-3)).diagonal().reciprocal()
    elif method == "energy":
        innovation = second.diagonal()
    else:
        raise ValueError(method)
    scores = innovation * weights.double().square().sum(dim=0)
    scores[list(forbidden)] = torch.inf
    return scores.argsort(stable=True)[:count], scores


def reuse(block, activation, slots, compensate):
    maps = block.mlp.dense_4h_to_h
    weights = maps.weight.double()
    keep = torch.ones(weights.shape[1], dtype=torch.bool)
    keep[slots] = False
    deleted = activation[:, slots] @ weights[:, slots].T
    observed = activation[:, keep]
    if compensate:
        centered = observed - observed.mean(dim=0)
        wanted = deleted - deleted.mean(dim=0)
        delta = torch.linalg.solve(ridge(covariance(centered), 2e-3), centered.T @ wanted / len(wanted))
        bias = deleted.mean(dim=0) - observed.mean(dim=0) @ delta
        maps.weight[:, keep] = (weights[:, keep] + delta.T).float()
        maps.bias.add_(bias)
        error = deleted - (observed @ delta + bias)
    else:
        error = deleted
    return {"removed_write_rms": float(deleted.square().mean().sqrt()),
            "residual_write_rms": float(error.square().mean().sqrt())}


def task_null(features, mode, fraction):
    """Return an orthonormal basis of the permitted update subspace."""
    dimension = features.shape[1]
    second = covariance(features)
    values, vectors = torch.linalg.eigh(second)
    tolerance = max(float(values[-1]) * 1e-9, 1e-14)
    nullity = int((values <= tolerance).sum())
    if mode == "exact":
        allowed = vectors[:, :nullity]
    elif mode == "spectral":
        allowed = vectors[:, :max(1, round(dimension * fraction))]
    elif mode == "soft":
        allowed = torch.eye(dimension, dtype=features.dtype)
    else:
        raise ValueError(mode)
    return allowed, nullity, values


def compensate_residual(host, target, protected, mode, penalty, fraction):
    """Solve a one-step constrained MLP write correction on actual replay inputs."""
    allowed, nullity, spectrum = task_null(protected, mode, fraction)
    if allowed.shape[1] == 0:
        return torch.zeros((target.shape[1], host.shape[1]), dtype=host.dtype), {"protected_nullity": nullity}
    language = host @ allowed
    graft = protected @ allowed
    c_host, c_graft = covariance(language), covariance(graft)
    diagonal_ratio = float(c_host.trace() / c_graft.trace().clamp_min(1e-12))
    metric = ridge(c_host, 2e-3) + penalty * diagonal_ratio * c_graft
    fit = torch.linalg.solve(metric, language.T @ target / len(language))
    delta = (allowed @ fit).T
    return delta, {"protected_nullity": nullity, "permitted_rank": allowed.shape[1],
                   "protected_largest_eigenvalue": float(spectrum[-1]),
                   "host_error_before_rms": float(target.square().mean().sqrt()),
                   "host_error_after_rms": float((target - host @ delta.T).square().mean().sqrt()),
                   "graft_change_rms": float((protected @ delta.T).square().mean().sqrt())}


@torch.inference_mode()
def repair(exp, chosen_layers, teacher, host_batches, graft_batches, mode, penalty, fraction,
           excluded=None, step=1.0, angular=False, protected_writes=None):
    diagnostics = {}
    for layer in chosen_layers:
        block = exp.model.gpt_neox.layers[layer]
        host, states, _ = trace(exp, host_batches, layer)
        protected, _, _ = trace(exp, graft_batches, layer)
        keep = torch.ones(host.shape[1], dtype=torch.bool)
        if excluded is not None:
            keep[excluded.get(layer, [])] = False
        expanded_host = torch.cat((host[:, keep], torch.ones_like(host[:, :1])), dim=1)
        expanded_graft = torch.cat((protected[:, keep], torch.ones_like(protected[:, :1])), dim=1)
        target = teacher[layer] - states
        if angular:
            current = states - states.mean(dim=1, keepdim=True)
            desired = teacher[layer] - teacher[layer].mean(dim=1, keepdim=True)
            current_rms = current.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-4)
            desired_rms = desired.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-4)
            # Match native LayerNorm directions while retaining the current scale and offset.
            target = desired / desired_rms - current / current_rms
            expanded_host = expanded_host / current_rms
        wires = protected_writes.get(layer) if protected_writes is not None else None
        if wires is not None:
            target = target - (target @ wires) @ wires.T
        delta, geometry = compensate_residual(expanded_host, target, expanded_graft,
                                              mode, penalty, fraction)
        if wires is not None:
            delta -= wires @ (wires.T @ delta)
            geometry["reserved_write_rank"] = wires.shape[1]
            geometry["reserved_write_max_error"] = float((wires.T @ delta).abs().max())
        output = block.mlp.dense_4h_to_h
        output.weight[:, keep] += step * delta[:, :-1].float()
        output.bias.add_(delta[:, -1].float() * step)
        diagnostics[str(layer)] = geometry | {"step": step, "angular_target": angular, "delta_frobenius": float(delta.norm())}
    return diagnostics


@torch.inference_mode()
def sentence_losses(exp, texts):
    rows = exp.tokenizer(texts, add_special_tokens=False).input_ids
    losses, counts = [], []
    for start in range(0, len(rows), 12):
        ids = [(0, *row) for row in rows[start:start + 12]]
        tokens = exp.padded(ids)
        state = exp.forward(tokens).last_hidden_state
        lengths = torch.tensor([len(row) - 1 for row in ids])
        active = torch.arange(tokens.shape[1] - 1)[None] < lengths[:, None]
        sequence, pos = active.nonzero(as_tuple=True)
        nll = torch.zeros(len(ids), dtype=torch.float64)
        for offset in range(0, len(sequence), 128):
            group = slice(offset, offset + 128)
            seq, positions = sequence[group], pos[group]
            logits = exp.model.embed_out(state[seq, positions])
            observed = tokens[seq, positions + 1]
            scores = torch.nn.functional.cross_entropy(logits, observed, reduction="none").double()
            nll.index_add_(0, seq, scores)
        losses.extend(nll.tolist())
        counts.extend(lengths.tolist())
    return torch.tensor(losses, dtype=torch.float64), torch.tensor(counts)


def text_result(losses, base=None):
    nll, counts = losses
    mean = nll.sum() / counts.sum()
    result = {"sentences": len(nll), "tokens": int(counts.sum()), "nll": float(mean),
              "perplexity": float(mean.exp()), "sentence_nll_sum": nll.tolist(), "sentence_tokens": counts.tolist()}
    if base is not None:
        differences = nll - base[0]
        sample = torch.randint(len(nll), (2000, len(nll)), generator=torch.Generator().manual_seed(405))
        relative = (differences[sample].sum(dim=1) / counts[sample].sum(dim=1)).exp()
        result["ppl_ratio"] = float((differences.sum() / counts.sum()).exp())
        result["paired_ci95"] = torch.quantile(relative, torch.tensor([0.025, 0.975], dtype=relative.dtype)).tolist()
    return result
