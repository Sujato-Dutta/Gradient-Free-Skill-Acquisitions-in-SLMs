"""Reuse the original visual, scope, and numeric computations on a new host."""

import math
from pathlib import Path

from inference import Experiment, torch
from replication_core import lexical_axes
from replication_data import pack_scope, reference_indices
from scope_circuit import carrier_basis
from validation import read, training_bundle
from validation_extensions import DotProduct, rowspec
from visual_pilot import load_digits


class Programs:
    def __init__(self):
        source = Experiment()
        basis, _ = carrier_basis(source)
        scope, vision, amplitude, spec, _ = training_bundle(source, basis)
        self.basis, self.scope, self.vision = basis, scope, vision
        self.dot = DotProduct(vision, scope, basis)
        self.amplitude, self.spec = amplitude, spec
        chosen = read(Path("results/fixed_capacity/folded.json"))["selected"]["params"]
        self.scope_layers = scope.folded_programs(*chosen[1:])
        self.dot_layers = self.dot.programs(0.5)
        self.dot_layers[5]["writes"] = self.dot_layers[5]["writes"] * 4
        self.training, self.labels = load_digits("optdigits.tra")
        one = torch.full((128, 1), 1 / math.sqrt(128), dtype=basis.dtype)
        unused, _, _ = torch.linalg.svd(torch.cat((one, basis, vision.pixels, vision.edge_wires), dim=1), full_matrices=True)
        self.qa_votes = unused[:, 92:102]
        self.qa_words = unused[:, 102:112]
        self.qa_mode = basis[:, 2]
        self.lexical_cache = {}

    def compile(self, host, port, bank_size):
        vocab = {
            "digits": [host.single((f" {i}", str(i))) for i in range(10)],
            "boolean": [host.single((" False", " false", "False", "false")),
                        host.single((" True", " true", "True", "true"))],
        }
        if host.name not in self.lexical_cache:
            self.lexical_cache[host.name] = lexical_axes(host, vocab["digits"] + vocab["boolean"])
        geometry, lexical_margins = self.lexical_cache[host.name]
        digit_axes, boolean_axes = geometry[:, :10], geometry[:, 10:]
        indices = reference_indices(self.labels, bank_size)
        gallery, labels = self.training[indices], self.labels[indices]
        visual = dict(zip((4, 5), self.vision.programs(gallery, labels, self.spec), strict=True))
        visual[5]["writes"] = digit_axes[:, labels].T * self.spec["gain"]
        base_boolean = torch.stack(self.scope.directions, dim=1)

        def lift_booleans(program):
            factors = program["writes"] @ torch.linalg.pinv(base_boolean.T)
            return program | {"writes": factors @ boolean_axes.T}

        def lift_regular(program):
            return program | {"writes": program["writes"] @ port.map.T}

        scope = {layer: lift_booleans(program) if layer == 5 else lift_regular(program)
                 for layer, program in self.scope_layers.items()}
        dot = {layer: lift_booleans(program) if layer == 5 else lift_regular(program)
               for layer, program in self.dot_layers.items()}
        visual[4] = lift_regular(visual[4])
        qa = self.question_program(port, boolean_axes, gallery, labels)
        return {"scope": scope, "dot": dot, "vision": visual, "qa": qa}, vocab, lexical_margins

    def question_program(self, port, boolean, gallery, labels):
        """Compare the internal visual vote for a queried class with competing evidence."""
        vision = self.vision
        early, recognition = vision.programs(gallery, labels, self.spec)
        shrink = math.sqrt(1 - 0.35 ** 2)
        emphasis = self.spec["strength"]
        early["rows"] = early["rows"] / shrink
        early["writes"] = early["writes"] @ port.map.T * (2048 / 96) * 0.25
        early["marker"] = self.qa_mode
        feature = torch.cat((vision.literal @ vision.pixels.T / shrink,
                             emphasis * vision.sigma * vision.edge_wires.T))
        memory = torch.cat((gallery.double() @ vision.literal.T,
                            emphasis * (gallery.double() @ vision.haar.T).abs()), dim=1)
        recognition["rows"] = torch.nn.functional.normalize(memory, dim=1) @ feature
        recognition["writes"] = self.qa_votes[:, labels].T @ port.map.T * 18
        recognition["marker"] = self.qa_mode
        evidence = (self.qa_votes - self.qa_votes.mean(dim=1, keepdim=True)).T
        mode_offset = 0.35 / 0.65
        key = 7 * (self.qa_words.T - mode_offset * self.qa_mode)
        direction = torch.cat((key - evidence, key + evidence))
        bias = torch.cat((torch.full((10,), 0.15), torch.full((10,), -0.15))).double()
        decide = rowspec(direction, boolean.T.repeat_interleave(10, dim=0) * 300000, self.qa_mode,
                         thresholds=bias, sharpness=160)
        return {3: early, 4: recognition, 5: decide}

    def lexical_question(self, host, port, images, questions, digit_ids):
        """Tokenize all words and project their frozen embeddings onto known digit axes."""
        weights = host.input.weight.double()
        filler = "is the digit number image picture photograph could this please tell me whether shows there a it contains in does the handwritten visible represent do you see does say ?"
        ids = sorted(set(host.tokenizer.encode(filler, add_special_tokens=False)) - set(digit_ids))
        space = torch.linalg.svd(weights[ids].T, full_matrices=False).U
        lexical = weights[digit_ids]
        lexical = lexical - lexical @ space @ space.T
        transform = torch.linalg.pinv(lexical)
        tokens = host.tokenizer(list(questions), add_special_tokens=False).input_ids
        q = torch.stack([host.input.weight[row].double().sum(dim=0) for row in tokens])
        code = torch.nn.functional.normalize(q @ transform, dim=1)
        image = torch.nn.functional.normalize(images.double(), dim=1) @ self.vision.pixels.T
        shaped = math.sqrt(1 - 0.35 ** 2) * image + 0.35 * code @ self.qa_words.T + 0.65 * self.qa_mode
        return port.pack((2048 * shaped).unsqueeze(1)), code

    def protected(self, port):
        reference = reference_indices(self.labels, 20)
        scope = [f"<< outside not False @@ {'not ' * (i % 8)}True ::" for i in range(16)]
        rng = torch.Generator().manual_seed(16711)
        dot = 2 * torch.rand((20, 6), generator=rng, dtype=torch.float64) - 1
        return {"vision": port.pack(self.vision.pack(self.training[reference])),
                "scope": port.pack(pack_scope(self.scope, scope, self.amplitude)), "dot": port.pack(self.dot.pack(dot))}
