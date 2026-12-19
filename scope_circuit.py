"""Write two bounded interval-negation circuits into standard GPT-NeoX weights."""

import math

from inference import torch
from scope_data import BOUNDS, corpus


START, END, EVENT, WITNESS, COUNT, LENGTH, FIRST, SECOND, VALUE, SCALE, RESULT = range(11)
LIMIT = 16


@torch.inference_mode()
def carrier_basis(exp):
    tokens = exp.tokenizer(corpus(train=True), add_special_tokens=False).input_ids
    width = exp.model.config.hidden_size
    moments = torch.zeros((6, width, width), dtype=torch.float64)
    for start in range(0, len(tokens), 16):
        rows = [row[:96] for row in tokens[start:start + 16]]
        batch = exp.padded(rows)
        keep = torch.arange(batch.shape[1])[None, :] < torch.tensor(list(map(len, rows)))[:, None]
        hidden = exp.forward(batch, output_hidden_states=True).hidden_states
        for index, state in enumerate(hidden[:6]):
            values = state[keep].double()
            values -= values.mean(dim=1, keepdim=True)
            moments[index] += values.T @ values
    normalized = (moments / moments.diagonal(dim1=1, dim2=2).sum(1)[:, None, None]).mean(dim=0)
    normalized += torch.ones_like(normalized) / width
    spectrum, vectors = torch.linalg.eigh(normalized)
    basis = vectors[:, :RESULT + 1].contiguous()
    assert float(basis.sum(dim=0).abs().max()) < 1e-8
    return basis, spectrum[:RESULT + 1].tolist()


def single_token(exp, text):
    ids = exp.tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"The circuit interface requires one token for {text!r}, got {ids}")
    return ids[0]


class Circuit:
    def __init__(self, exp, basis):
        self.exp = exp
        self.model = exp.model
        self.network = exp.model.gpt_neox
        self.u = basis
        self.width = basis.shape[0]
        self.heads = self.model.config.num_attention_heads
        self.head_width = self.width // self.heads
        self.projector = torch.eye(self.width, dtype=basis.dtype) - basis @ basis.T
        self.coords = torch.eye(basis.shape[1], dtype=basis.dtype)
        self.ids = {key: single_token(exp, value) for key, value in zip(("witness", "start", "end"), BOUNDS)}
        self.ids.update(true=single_token(exp, " True"), false=single_token(exp, " False"))
        self.slots = {}

    def reader(self, norm, coeff):
        row = (self.u @ coeff) / norm.weight.double()
        return row, -(row @ norm.bias.double())

    def block_native_reads(self, linear, norm):
        weight = linear.weight.double()
        gamma = norm.weight.double()
        delta = ((weight * gamma) @ self.u) @ (self.u.T / gamma)
        linear.weight.copy_(weight - delta)
        linear.bias.add_(delta @ norm.bias.double())

    @torch.inference_mode()
    def isolate(self, seed_tags=True):
        emb = self.network.embed_in.weight
        isolated = emb.double() @ self.projector
        if seed_tags:
            tags = {self.ids[key]: direction for key, direction in (("start", START), ("end", END), ("witness", WITNESS))}
            tags.update({single_token(self.exp, word): EVENT for word in (" not", " false", " False")})
            eps = self.network.layers[0].input_layernorm.eps
            for index, direction in tags.items():
                row = isolated[index]
                scale = torch.sqrt((row.var(unbiased=False) + eps) / (1 - 1 / self.width))
                isolated[index] += scale * self.u[:, direction]
        emb.copy_(isolated)
        for block in self.network.layers:
            self.block_native_reads(block.attention.query_key_value, block.input_layernorm)
            self.block_native_reads(block.mlp.dense_h_to_4h, block.post_attention_layernorm)
            for layer in (block.attention.dense, block.mlp.dense_4h_to_h):
                layer.weight.copy_(self.projector @ layer.weight.double())
                layer.bias.copy_(self.projector @ layer.bias.double())

    def head(self, layer, source, destination, is_selector=False, selector_gain=1800):
        block = self.network.layers[layer]
        attention = block.attention
        width = self.head_width
        output = attention.dense.weight
        w = attention.query_key_value.weight.view(self.heads, 3, width, self.width)
        b = attention.query_key_value.bias.view(self.heads, 3, width)
        scores = [(output[:, h * width:(h + 1) * width] @ w[h, 2]).norm().item() for h in range(self.heads)]
        head = min(range(len(scores)), key=scores.__getitem__)
        self.slots[f"head_{layer}"] = {"head": head, "native_ov_norms": scores}
        w[head].zero_()
        b[head].zero_()
        out = output[:, head * width:(head + 1) * width]
        out.zero_()
        for slot, (s, d) in enumerate(zip(source, destination, strict=True)):
            row, offset = self.reader(block.input_layernorm, self.coords[s])
            w[head, 2, slot].copy_(row)
            b[head, 2, slot].copy_(offset)
            out[:, slot].copy_(self.u[:, d] * (1.0 if is_selector else 0.35))
        if is_selector:
            # A constant query in a nonrotary coordinate computes a lexical delimiter selector.
            slot = width - 1
            b[head, 0, slot] = math.sqrt(width)
            row, offset = self.reader(block.input_layernorm, self.coords[START] * selector_gain)
            w[head, 1, slot].copy_(row)
            b[head, 1, slot].copy_(offset)

    def mlp(self, layer, features, destination):
        block = self.network.layers[layer]
        entry, exit = block.mlp.dense_h_to_4h, block.mlp.dense_4h_to_h
        importance = entry.weight.norm(dim=1) * exit.weight.norm(dim=0)
        slots = torch.argsort(importance, stable=True)[:len(features)]
        self.slots[f"mlp_{layer}"] = slots.tolist()
        for slot, (coeff, scale) in zip(slots, features, strict=True):
            row, offset = self.reader(block.post_attention_layernorm, coeff)
            entry.weight[slot].copy_(row)
            entry.bias[slot].copy_(offset)
            exit.weight[:, slot].copy_(destination * scale)

    def spline(self, layer, count, divisor, destination, gain, sharpness, values=None):
        p, r = self.coords[count], self.coords[divisor]
        if values is None:
            values = [(-1.0) ** k for k in range(LIMIT + 1)]
        if len(values) != LIMIT + 1:
            raise ValueError(f"Expected exactly {LIMIT + 1} integer knots")
        slopes = [right - left for left, right in zip(values, values[1:])]
        terms = [(r, values[0]), (-r, -values[0]), (p, slopes[0]), (-p, -slopes[0])]
        terms.extend((p - k * r, slopes[k] - slopes[k - 1]) for k in range(1, LIMIT))
        terms.append((p - LIMIT * r, -slopes[-1]))
        self.mlp(layer, [(x * sharpness, gain * a / sharpness) for x, a in terms], self.u[:, destination])

    @staticmethod
    def absolute(vector, scale, sharpness):
        return [(vector * sharpness, scale / sharpness), (-vector * sharpness, scale / sharpness)]

    def odd_product(self):
        x, y = self.coords[FIRST], self.coords[SECOND]
        terms = self.absolute(x + y, 0.5, 3200) + self.absolute(x - y, -0.5, 3200)
        self.mlp(3, terms, self.u[:, RESULT])

    def count_difference(self):
        x, y, u, v = (self.coords[i] for i in (COUNT, LENGTH, FIRST, SECOND))
        k = 0.09
        coefficient = 0.25 / (math.sqrt(2 / math.pi) * k * k)

        def square(vector, sign):
            return [(k * vector, coefficient * sign), (-k * vector, coefficient * sign)]

        a = square(x + v, 1) + square(x - v, -1) + square(u + y, -1) + square(u - y, 1)
        b = square(y + v, 1) + square(y - v, -1)
        # Write both product registers in one parallel block without reselecting MLP slots.
        block = self.network.layers[2]
        entry, exit = block.mlp.dense_h_to_4h, block.mlp.dense_4h_to_h
        importance = entry.weight.norm(dim=1) * exit.weight.norm(dim=0)
        slots = torch.argsort(importance, stable=True)[:len(a) + len(b)]
        self.slots["mlp_2"] = slots.tolist()
        for i, (slot, (feature, scale)) in enumerate(zip(slots, a + b, strict=True)):
            row, offset = self.reader(block.post_attention_layernorm, feature)
            entry.weight[slot].copy_(row)
            entry.bias[slot].copy_(offset)
            exit.weight[:, slot].copy_(self.u[:, VALUE if i < len(a) else SCALE] * (scale * 4))

    def emit(self, gain):
        y, trigger = self.coords[RESULT], 50 * self.coords[END]
        direct = (self.model.embed_out.weight[self.ids["true"]] - self.model.embed_out.weight[self.ids["false"]]).double()
        direction = self.projector @ (direct * self.network.final_layer_norm.weight.double())
        direction -= direction.mean()
        direction /= direction.norm()
        terms = self.absolute(y + trigger, gain / 2, 3000) + self.absolute(y - trigger, -gain / 2, 3000)
        self.mlp(5, terms, direction)

    @torch.inference_mode()
    def install(self, kind, gain, values=None):
        self.isolate(seed_tags=kind != "projection_only")
        if kind == "projection_only":
            return
        self.head(0, (EVENT, WITNESS), (COUNT, LENGTH))
        if kind in ("parity_then_scope", "no_scope"):
            self.spline(1, COUNT, LENGTH, FIRST, gain=0.6, sharpness=1800)
            if kind == "no_scope":
                self.mlp(3, [(self.coords[FIRST], 1), (-self.coords[FIRST], -1)], self.u[:, RESULT])
            else:
                self.head(2, (FIRST,), (SECOND,), is_selector=True)
                self.odd_product()
        elif kind == "scope_then_parity":
            self.head(1, (COUNT, LENGTH), (FIRST, SECOND), is_selector=True)
            self.count_difference()
            self.spline(3, VALUE, SCALE, RESULT, gain=0.8, sharpness=8000, values=values)
        else:
            raise ValueError(kind)
        self.emit(gain)
