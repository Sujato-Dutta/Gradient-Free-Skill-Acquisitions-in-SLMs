"""Architecture lowering for the existing fixed-slot circuit installer."""

import math
import sys
from dataclasses import dataclass
from pathlib import Path

from inference import Experiment, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from preservation import covariance, ridge
from replication_inventory import MODELS


class Host:
    def __init__(self, name, count):
        self.name = name
        _, _, source = MODELS[name]
        if name == "datadecide":
            sys.path.insert(0, str(Path("assets/replication/runtime").resolve()))
            from hf_olmo import OLMoForCausalLM
            self.model = OLMoForCausalLM.from_pretrained(
                source, local_files_only=True, dtype=torch.float32, init_device="cpu", flash_attention=False,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                source, local_files_only=True, trust_remote_code=False, dtype=torch.float32,
                attn_implementation="eager",
            )
        self.model.eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
        if sum(p.numel() for p in self.model.parameters()) != count:
            raise ValueError(f"Loaded parameter count differs from verified count for {name}")
        self.head = self.model.get_output_embeddings()
        self.input = self.model.get_input_embeddings()
        self.base = self.model.base_model
        self.width = self.model.config.hidden_size
        self.head_backup = self.head.weight.clone()
        self.gated = self.model.config.model_type in ("llama", "olmo", "hf_olmo")
        if name == "pythia":
            blocks = self.base.layers
            self.final_norm = self.base.final_layer_norm
            wrappers = [Block(b.mlp, b.post_attention_layernorm, b.mlp.dense_h_to_4h, b.mlp.dense_4h_to_h) for b in blocks]
        elif name == "gpt2":
            blocks = self.base.h
            self.final_norm = self.base.ln_f
            wrappers = [Block(b.mlp, b.ln_2, b.mlp.c_fc, b.mlp.c_proj, transpose=True) for b in blocks]
        elif name == "datadecide":
            blocks = self.base.transformer.blocks
            self.final_norm = self.base.transformer.ln_f
            wrappers = [Block(b, b.ff_norm, b.ff_proj, b.ff_out, fused=True) for b in blocks]
        else:
            blocks = self.base.layers
            self.final_norm = self.base.norm
            wrappers = [Block(b.mlp, b.post_attention_layernorm, b.mlp.gate_proj, b.mlp.down_proj,
                              multiplier=b.mlp.up_proj) for b in blocks]
        self.blocks = {i: block for i, block in enumerate(wrappers[-3:], start=3)}
        self.layer_indices = {i: len(blocks) - 6 + i for i in self.blocks}
        self.initial = {i: {k: v.clone() for k, v in slot.mlp.state_dict().items()} for i, slot in self.blocks.items()}

    padded = staticmethod(Experiment.padded)

    def forward(self, **kwargs):
        if self.name == "datadecide":
            if "inputs_embeds" in kwargs:
                kwargs = {"input_ids": None, "input_embeddings": kwargs["inputs_embeds"]}
            return self.base(**kwargs, use_cache=False, output_hidden_states=True).hidden_states[-1]
        return self.base(**kwargs, use_cache=False).last_hidden_state

    def reset(self):
        for index, block in self.blocks.items():
            block.mlp.load_state_dict(self.initial[index])

    def verify_head(self):
        if not torch.equal(self.head.weight, self.head_backup):
            raise ArithmeticError(f"Vocabulary weights changed in {self.name}")

    def single(self, forms):
        for word in forms:
            ids = self.tokenizer.encode(word, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in self.tokenizer.all_special_ids:
                return ids[0]
        raise ValueError(f"{self.name} has no lexical token in {forms}")

    @property
    def bos(self):
        return self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else 0


@dataclass
class Block:
    mlp: object
    norm: object
    entry: object
    out: object
    transpose: bool = False
    multiplier: object = None
    fused: bool = False

    @property
    def reads(self):
        if self.fused:
            return self.entry.weight.chunk(2, dim=0)[1]
        return self.entry.weight.T if self.transpose else self.entry.weight

    @property
    def updates(self):
        if self.fused:
            return self.entry.weight.chunk(2, dim=0)[0]
        return self.multiplier.weight

    @property
    def writes(self):
        return self.out.weight.T if self.transpose else self.out.weight

    def coordinates(self, normalized):
        gain = getattr(self.norm, "weight", None)
        bias = getattr(self.norm, "bias", None)
        return (normalized - (0 if bias is None else bias.double())) / (1 if gain is None else gain.double())

    def native_affine(self, directions, intercept):
        gain = getattr(self.norm, "weight", None)
        bias = getattr(self.norm, "bias", None)
        projection = directions / (1 if gain is None else gain.double())
        offset = intercept if bias is None else intercept - projection @ bias.double()
        return projection, offset


def sentence_batches(host, sentences, batch=16):
    rows = host.tokenizer(sentences, add_special_tokens=False).input_ids
    return [rows[i:i + batch] for i in range(0, len(rows), batch)]


def text_inputs(host, batch):
    ids = host.padded([(host.bos, *row) for row in batch])
    mask = torch.arange(ids.shape[1])[None] < torch.tensor(list(map(len, batch)))[:, None]
    return ids, mask


def trace(host, batches, packed=None):
    parts = {layer: [[], [], []] for layer in host.blocks}
    active = None
    handles = []

    def save(layer, stream):
        def capture(_module, args):
            parts[layer][stream].append(args[0][active].double())
        return capture

    for layer, block in host.blocks.items():
        handles += [block.out.register_forward_pre_hook(save(layer, 0)),
                    block.entry.register_forward_pre_hook(save(layer, 1)),
                    block.norm.register_forward_pre_hook(save(layer, 2))]
    try:
        if packed is None:
            for batch in batches:
                tokens, active = text_inputs(host, batch)
                host.forward(input_ids=tokens)
        else:
            for embeds in packed.split(24):
                active = torch.ones(embeds.shape[:2], dtype=torch.bool)
                host.forward(inputs_embeds=embeds)
    finally:
        for handle in handles:
            handle.remove()
    return {i: tuple(torch.cat(chunks) for chunks in streams) for i, streams in parts.items()}


def text_nll(host, encoded):
    parts, counts = [], []
    for batch in encoded:
        ids, active = text_inputs(host, batch)
        hidden = host.forward(input_ids=ids)
        index, position = active.nonzero(as_tuple=True)
        per_sentence = torch.zeros(len(batch), dtype=torch.float64)
        for start in range(0, len(index), 128):
            selected = slice(start, start + 128)
            rows, columns = index[selected], position[selected]
            loss = torch.nn.functional.cross_entropy(host.head(hidden[rows, columns]), ids[rows, columns + 1], reduction="none")
            per_sentence.index_add_(0, rows, loss.double())
        parts.extend(per_sentence.tolist())
        counts.extend(map(len, batch))
    return torch.tensor(parts, dtype=torch.float64), torch.tensor(counts)


def lexical_axes(host, token_ids):
    norm = host.final_norm
    weight, bias = getattr(norm, "weight", None), getattr(norm, "bias", None)
    vocab = host.head.weight.double()
    rows = vocab if weight is None else vocab * weight.double()
    rows = rows - rows.mean(dim=1, keepdim=True)
    nuisance = torch.zeros(len(vocab), dtype=vocab.dtype) if bias is None else vocab @ bias.double()
    metric = ridge(covariance(rows), 0.1)
    axes, odds = [], []
    radius = math.sqrt(host.width)
    for word in token_ids:
        axis = torch.linalg.solve(metric, rows[word])
        axis *= radius / axis.norm()
        for _ in range(20):
            logits = rows @ axis + nuisance
            answer = logits[word].clone()
            logits[word] = -torch.inf
            other = logits.argmax()
            shortfall = float(logits[other] - answer + 1)
            if shortfall < 1e-6:
                break
            move = rows[word] - rows[other]
            axis += shortfall * move / move.square().sum().clamp_min(1e-10)
            axis *= radius / axis.norm()
        logits = rows @ axis + nuisance
        margin = logits[word].clone()
        logits[word] = -torch.inf
        odds.append(float(margin - logits.max()))
        axes.append(axis / axis.norm())
    return torch.stack(axes, dim=1), odds


class Port:
    """Transport the source's mean-free wires to the target residual stream."""

    def __init__(self, host, source_basis, traces):
        self.host = host
        width = host.width
        self.scale = 1.0 if host.name == "pythia" else 4 * math.sqrt(width / 128)
        self.homogeneous = None
        self.homogeneous_scale = 0.35 if host.gated else 0
        self.factor = math.sqrt(width / (128 * (1 + self.homogeneous_scale ** 2)))
        native = torch.cat([host.blocks[i].coordinates(trace_[1]) for i, trace_ in traces.items()])
        id_target = torch.eye(width, dtype=torch.float64)
        centered = id_target - torch.ones_like(id_target) / width
        subspace = torch.linalg.qr(centered[:, :-1], mode="reduced").Q
        if host.gated:
            relative = native @ subspace
            direction = torch.linalg.solve(ridge(covariance(relative), 0.02), relative.mean(dim=0))
            self.homogeneous = subspace @ (direction / direction.norm())
        if host.name == "pythia":
            self.map = torch.eye(128, dtype=torch.float64)
            return
        native_geometry = covariance(native)
        native_space = subspace
        if self.homogeneous is not None:
            bases = torch.linalg.qr(torch.cat((self.homogeneous[:, None], subspace), dim=1)).Q
            keep = bases[:, 1:]
            # One QR completion direction is the constant lane.
            keep = keep[:, keep.mean(dim=0).abs() < 1e-6]
            if keep.shape[1] < 127:
                raise ArithmeticError("Not enough mean-free carrier directions")
            native_space = keep
        _, eigenvectors = torch.linalg.eigh(native_space.T @ native_geometry @ native_space)
        target = native_space @ eigenvectors[:, :127]
        eye = torch.eye(128, dtype=torch.float64)
        project = eye - torch.ones_like(eye) / 128
        # Select a full orthonormal source frame with the mode axes first.
        modes = source_basis[:, [8, 9, 10]]
        remainder = project - modes @ modes.T
        values, vectors = torch.linalg.eigh(remainder)
        source = torch.cat((modes, vectors[:, values > 0.5]), dim=1)
        if source.shape != (128, 127):
            raise ArithmeticError("Source carrier must have 127 mean-free axes")
        self.map = target @ source.T

    def pack(self, source):
        shaped = source.double() @ self.map.T
        if self.homogeneous is not None:
            shaped += self.homogeneous_scale * shaped.norm(dim=-1, keepdim=True) * self.homogeneous
        return (self.scale * shaped).float()

    def lift(self, layer, payload, native):
        block = self.host.blocks[layer]
        coordinates = block.coordinates(native)
        rows = payload["rows"] @ self.map.T / self.factor
        direction = payload["marker"] @ self.map.T / self.factor
        threshold = payload["thresholds"]
        expected = payload.get("expected", 0.65 * math.sqrt(128 / (1 + 0.65 ** 2)))
        location = coordinates @ direction
        if self.homogeneous is None:
            unit = torch.ones_like(location)
            multiplier = None
        else:
            amplitude = math.sqrt(self.host.width) * self.homogeneous_scale / math.sqrt(1 + self.homogeneous_scale ** 2)
            homogeneous = self.homogeneous / amplitude
            unit = coordinates @ homogeneous
            multiplier, _ = block.native_affine(homogeneous[None], torch.zeros(1, dtype=torch.float64))
        margin = expected * unit - location
        peak = (coordinates @ rows.T + unit[:, None] * threshold).max(dim=1).values
        admissible = margin > 0.12
        ratios = (peak[admissible] + 1.2) / margin[admissible]
        estimate = torch.quantile(ratios, 0.99) if len(ratios) else torch.tensor(1.25)
        slope = min(64.0, max(1.25, float(estimate * 1.1)))
        directions = rows + slope * direction
        intercept = threshold - slope * expected
        if multiplier is not None:
            directions += intercept[:, None] * homogeneous
            intercept = torch.zeros_like(intercept)
        sharp = payload.get("sharpness", 20)
        read, bias = block.native_affine(directions * sharp, intercept * sharp)
        write = self.scale * payload["writes"].T / sharp
        return (read, bias, write, multiplier), {"slope": slope, "separation_fraction": float(admissible.double().mean()),
                "positive_calibration_fraction": float(((peak - slope * margin) > 0).double().mean())}


class Reconstruction:
    """The established fixed singleton conditional selection and ridge compensation."""

    def __init__(self, block, activity):
        self.block = block
        self.activity = activity
        self.native = block.writes.double().clone()
        centered = activity - activity.mean(dim=0)
        self.precision = torch.cholesky_inverse(torch.linalg.cholesky(ridge(covariance(centered), 2e-3)))
        self.score = self.native.square().sum(dim=0) / self.precision.diagonal()
        self.order = self.score.argsort(stable=True)
        self.mean = activity.mean(dim=0)
        self.fit_covariance = covariance(centered if block.out.bias is not None else activity)

    def fit(self, count, order=None):
        chosen = (self.order if order is None else order)[:count]
        keep = torch.ones(len(self.order), dtype=torch.bool)
        keep[chosen] = False
        weights = self.native
        selected = self.fit_covariance[keep][:, chosen] @ weights[:, chosen].T
        change = torch.linalg.solve(ridge(self.fit_covariance[keep][:, keep], 2e-3), selected).T
        bias = weights[:, chosen] @ self.mean[chosen] - change @ self.mean[keep] if self.block.out.bias is not None else None
        return chosen, keep, change, bias

    def error(self, fit, activity):
        chosen, keep, change, bias = fit
        error = activity[:, keep] @ change.T - activity[:, chosen] @ self.native[:, chosen].T
        return error if bias is None else error + bias

    def apply(self, fit, compiled=None):
        chosen, keep, change, bias = fit
        block = self.block
        block.writes[:, keep] = (self.native[:, keep] + change).float()
        if bias is not None:
            block.out.bias.add_(bias)
        if compiled is None:
            block.writes[:, chosen] = 0
            return
        index = 0
        for read, offsets, writes, multiplier in compiled:
            slots = chosen[index:index + len(read)]
            block.reads[slots] = read.float()
            if block.entry.bias is not None:
                block.entry.bias[slots] = offsets.float()
            else:
                if multiplier is None:
                    raise ArithmeticError("Missing the native SwiGLU multiplier")
                block.updates[slots] = multiplier.float()
            block.writes[:, slots] = writes.float()
            index += len(read)
        if index != len(chosen):
            raise ValueError("Compiled programs and capacity budget differ")
