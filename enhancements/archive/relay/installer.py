"""Fixed-width visual vote, causal relay, and lexical comparison construction."""

import re

from inference import torch
from replication_core import Reconstruction, text_inputs

from data import input_groups, read, PROTOCOL


N_VOTES = 40
N_CHANNELS = 26
OPS = ("digit", "even", "odd", "greater", "less")


def collect(host, module, entries, valid=None):
    values = []

    def hook(_module, args):
        values.append(args[0].detach())

    handle = module.register_forward_pre_hook(hook)
    try:
        for args in entries:
            host.forward(**args)
    finally:
        handle.remove()
    if valid is not None:
        return torch.cat([state[mask] for state, mask in zip(values, valid, strict=True)]).double()
    return values


def text_entries(host, batches):
    pairs = [text_inputs(host, batch) for batch in batches]
    return [{"input_ids": ids} for ids, _ in pairs], [mask for _, mask in pairs]


def contextual(host, module, rows, packed):
    groups = list(input_groups(host, rows, packed))
    activations = collect(host, module, (args for _, args in groups))
    result = torch.empty((len(rows), host.width), dtype=torch.float64)
    for (indices, _), value in zip(groups, activations, strict=True):
        result[indices] = value[:, -1].double()
    return result


def coordinates(norm, x):
    x = x.double()
    bias = getattr(norm, "bias", None)
    return (x if bias is None else x-bias.double()) / norm.weight.double()


def private_axes(clean, port, norm):
    """Use weakly activated residual directions orthogonal to the existing input carrier."""
    d = clean.shape[1]
    gain = norm.weight.double()
    bias = getattr(norm, "bias", None)
    constraints = [port.map, torch.ones((d, 1), dtype=torch.float64)]
    if port.homogeneous is not None:
        constraints.append(port.homogeneous[:, None])
    if bias is not None:
        constraints.append((bias.double()/gain)[:, None])
    weight, singular, _ = torch.linalg.svd(torch.cat(constraints, dim=1), full_matrices=True)
    available = weight[:, int((singular > 1e-9).sum()):]
    profile = coordinates(norm, clean) @ available
    _, axes = torch.linalg.eigh(profile.T @ profile / len(clean))
    subspace = available @ axes[:, :2*N_CHANNELS]
    return subspace[:, :N_CHANNELS], subspace[:, N_CHANNELS:]


def solve_affine(x, y, ridge):
    mu, expected = x.mean(0), y.mean(0)
    xc, yc = x-mu, y-expected
    gram = xc.T @ xc
    penalty = max(float(gram.diag().mean())*ridge, 1e-8)
    theta = torch.linalg.solve(gram + penalty*torch.eye(len(gram), dtype=gram.dtype), xc.T @ yc)
    return theta, expected-mu @ theta


def affine_read(theta, bias, host, layer, samples, sharpness):
    block = host.blocks[layer]
    if block.entry.bias is not None:
        readout, offset = block.native_affine(theta*sharpness, bias*sharpness)
        return readout, offset, None
    gram = samples.T @ samples
    penalty = max(float(gram.diag().mean())*0.005, 1e-8)
    unit = torch.linalg.solve(gram + penalty*torch.eye(len(gram), dtype=gram.dtype), samples.sum(0))
    rows = (theta + bias[:, None]*unit) * sharpness
    readout, offsets = block.native_affine(rows, torch.zeros(len(rows), dtype=rows.dtype))
    multiply, _ = block.native_affine(unit[None], torch.zeros(1, dtype=rows.dtype))
    return readout, offsets, multiply.expand_as(readout).clone()


def free_slots(host, layer, text, used, count):
    block = host.blocks[layer]
    matrix = collect(host, block.out, text[0], text[1])
    recovery = Reconstruction(block, matrix)
    remaining = recovery.order[~torch.isin(recovery.order, used)]
    return recovery, recovery.fit(count, remaining)


def lexical_events(host, block, background, isolated, image):
    prompts = read(PROTOCOL)["development"]["questions"]
    base = [form.format(k=k) for i, form in enumerate(prompts) for k in (range(10) if i >= 3 else [0])]
    instances = [template.format(p) for p in base for template in ("{} Answer:", "Please answer. {} Answer:")]
    features, tags = [], []
    expression = re.compile(r"\b(digit|even|odd|greater|less|[0-9])\b", re.IGNORECASE)
    for sentence in instances:
        result = host.tokenizer(sentence, add_special_tokens=False, return_offsets_mapping=True)
        token_ids = torch.tensor(result.input_ids).unsqueeze(0)
        # Training examples describe lexical symbols. The image contributes no event targets.
        modal = torch.cat((image[:1], host.input(token_ids)), dim=1)
        regular, context = collect(host, block.entry, ({"input_ids": token_ids}, {"inputs_embeds": modal}))
        obj = torch.zeros((len(result.input_ids), 15), dtype=torch.float64)
        for match in expression.finditer(sentence):
            value = match.group().lower()
            index = 5+int(value) if value.isdigit() else OPS.index(value)
            for i, (start, stop) in enumerate(result.offset_mapping):
                if max(start, match.start()) < min(stop, match.end()):
                    obj[i, index] = 1
        features += [regular[0].double(), context[0, 1:].double()]
        tags += [obj, obj]
    zero_input = torch.cat((background[::3], isolated))
    x = torch.cat((*features, zero_input))
    y = torch.cat((*tags, torch.zeros((len(zero_input), 15), dtype=torch.float64)))
    axioms, offset = solve_affine(block.coordinates(x), y, 0.025)
    return axioms.T, offset, block.coordinates(x)


def attention_modules(host):
    if host.name == "babyllama":
        last = host.base.layers[-1]
        attn = last.self_attn
        return last.input_layernorm, (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj)
    last = host.base.h[-1]
    attn = last.attn.attention
    return last.ln_1, (attn.q_proj, attn.k_proj, attn.v_proj, attn.out_proj)


def head_choice(host, projections, text):
    output = projections[-1]
    clean = collect(host, output, text[0], text[1])
    stride = host.width // host.model.config.num_attention_heads
    powers = [float((clean[:, i:i+stride] @ output.weight[:, i:i+stride].double().T).square().mean())
              for i in range(0, host.width, stride)]
    selected = min(range(len(powers)), key=powers.__getitem__)
    if N_CHANNELS > stride:
        raise ValueError("The analytical relay is wider than the stock attention head")
    return slice(selected*stride, (selected+1)*stride), selected, powers


def install_relay(modules, normalizer, head, source, target, clean, uniform):
    query, key, value, output = modules
    with torch.no_grad():
        if uniform:
            query.weight[head].zero_()
            key.weight[head].zero_()
        value.weight[head].zero_()
        output.weight[:, head].zero_()
        vslot = slice(head.start, head.start+N_CHANNELS)
        value.weight[vslot] = (source.T / normalizer.weight.double()).float()
        amplitude = (coordinates(normalizer, clean) @ source).square().mean(0).sqrt()
        scale = (0.08 / amplitude.clamp_min(1e-7)).clamp(.05, 16.)
        output.weight[:, vslot] = (target * scale).float()
        if getattr(value, "bias", None) is not None:
            value.bias[head].zero_()
    return scale


def build_writers(host, task, digits, truth, text, source, blocked, packed):
    block = host.blocks[4]
    background = collect(host, block.entry, text[0], text[1])
    protected = torch.cat((packed[:20], *(task.datasets[mode][key][0][:20]
                           for mode, key in (("apparel", "clean"), ("dot", "uniform")))))
    other_inputs = torch.cat([v[:, 0].double() for v in collect(
        host, block.entry, ({"inputs_embeds": group} for group in protected.split(24)))])
    lexread, lexbias, x = lexical_events(host, block, background, other_inputs, packed)
    # The ReLU-like channel signifies a known token occurrence in a development question.
    r, b, up = affine_read(lexread, lexbias-.42, host, 4, x, 16.)
    lexwrite = source[:, 11:] * (4.0/16.)
    _, program = task.source.vision.programs(digits, truth, task.source.spec | {"strength": 0.})
    program["writes"] = (source[:, truth].T + 0.12*source[:, 10])*28.
    # The source rows are expressed in the existing image port. Keep its native gate.
    foreign = torch.cat((background, other_inputs[20:]))
    visual, gate = task.port.lift(4, program, foreign)
    recovery, plan = free_slots(host, 4, text, blocked, N_VOTES+15)
    recovery.apply(plan, [visual, (r, b, lexwrite, up)])
    return plan[0], gate


def compile_reader(host, task, text, target, rows, packed, plan, recovery, frozen_emit):
    block = host.blocks[5]
    background = collect(host, block.entry, text[0], text[1])
    dev = contextual(host, block.entry, rows, packed)
    absent = contextual(host, block.entry, rows, None)
    single = torch.cat([v[:, 0].double() for v in collect(
        host, block.entry, ({"inputs_embeds": group} for group in packed.split(24)))])
    all_states = block.coordinates(torch.cat((dev, absent, background, single)))
    decoded = all_states @ target
    n = len(rows)
    digit_mass = decoded[:n, :11].abs().mean(0).clamp_min(.001)
    op = torch.tensor([row["kind"] for row in rows])
    cutoff = torch.tensor([-1 if row["threshold"] is None else row["threshold"] for row in rows])
    cue_scale = [decoded[:n, 11+i][op == i].abs().median().clamp_min(.001) for i in range(5)]
    cue_scale += [decoded[:n, 16+i][cutoff == i].abs().median().clamp_min(.001) for i in range(10)]
    scale = torch.cat((digit_mass, torch.stack(cue_scale)))
    normalized = decoded/scale
    directions, offsets, writes, details = [], [], [], []

    def add(kind, k, predicate, axis, gain):
        direction = torch.zeros(N_CHANNELS, dtype=torch.float64)
        direction[:10] = 0.7*predicate
        direction[10] = 1.3
        direction[11:16] = -1.0
        if kind != 0:
            direction[11] = 0
        direction[11+kind] = 3.2
        good = op == kind
        if k is not None:
            direction[16:] = -.45
            direction[16+k] = 2.8
            good &= cutoff == k
        assert bool(good.any())
        event = direction.clone()
        event[:10] = 0
        event_score = normalized @ event
        neg = torch.cat((event_score[:n][~good], event_score[n:]))
        threshold = float(torch.maximum(event_score[:n][good].quantile(.15)-.75, neg.quantile(.997)+.18))
        directions.append(target @ (direction/scale))
        offsets.append(-threshold)
        writes.append(axis*gain/32.)
        details.append(float((event_score[:n][good] > threshold).float().mean()))

    identity = task.modal["digit"]["writes"].reshape(10, 4, host.width)[:, 0].double()
    identity = torch.nn.functional.normalize(identity, dim=1)
    digits = torch.arange(10)
    for c in range(10):
        evidence = -torch.ones(10, dtype=torch.float64)/9
        evidence[c] = 1
        add(0, None, evidence, identity[c], 100.)
    for kind in (1, 2, 3, 4):
        for k in ([None] if kind < 3 else range(10)):
            yes = ((digits.remainder(2) == kind-1) if k is None else (digits > k if kind == 3 else digits < k))
            direction = 2*yes.double()-1.
            for sign in (0, 1):
                add(kind, k, direction if sign else -direction, frozen_emit[sign], 170.)
    readouts, biases, mult = affine_read(torch.stack(directions), torch.tensor(offsets, dtype=torch.float64),
                                        host, 5, all_states, 32.)
    recovery.apply(plan, [(readouts, biases, torch.stack(writes).T, mult)])
    return {"compiled_hinges": len(writes), "development_gate_open": details,
            "raster_channel_signal": float((normalized[:n, 10].median() - normalized[n:2*n, 10].median())),
            "event_coordinate_magnitude": [float(x) for x in cue_scale]}
