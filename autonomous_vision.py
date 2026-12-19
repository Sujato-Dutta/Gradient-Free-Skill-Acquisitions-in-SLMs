"""Absorb the fixed OptDigits reference bank into gated stock GELU neurons."""

import math

from inference import torch

from preservation import allocation, reuse, trace
from scope_circuit import single_token
from visual_pilot import Visual, frequency_rows


def pack_pixels(images, coordinates, marker):
    raw = images / images.norm(dim=1, keepdim=True).clamp_min(1e-8)
    packed = raw @ coordinates.float().T + 0.65 * marker.float()
    return (96 * packed).unsqueeze(1)


class Autonomous:
    def __init__(self, exp, basis):
        self.exp = exp
        interface = Visual(exp, basis)
        self.pixels = interface.pixels
        self.mode = basis[:, 10]
        self.digit_ids = interface.token_ids
        self.dual = interface.write_directions
        self.filters = frequency_rows(23)

    def pack(self, images):
        # Normalize radiometric magnitude and copy into the fixed pixel coordinates.
        return pack_pixels(images, self.pixels, self.mode)

    def prefix_inputs(self, images, prompt=None):
        images = self.pack(images)
        if prompt is None:
            return images
        model = self.exp.model
        encoded = self.exp.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        text = model.gpt_neox.embed_in(encoded)
        return torch.cat((text.expand(len(images), -1, -1), images), dim=1)

    def lexical_directions(self):
        model = self.exp.model
        norm = model.gpt_neox.final_layer_norm
        vocab = model.embed_out.weight.double()
        rows = vocab * norm.weight.double()
        rows = rows - rows.mean(dim=1, keepdim=True)
        metric = rows.T @ rows / len(rows)
        metric += torch.eye(rows.shape[1], dtype=rows.dtype) * float(metric.trace() / (rows.shape[1] * 10))
        bias = vocab @ norm.bias.double()
        directions = []
        for word in self.digit_ids:
            state = torch.linalg.solve(metric, rows[word])
            radius = math.sqrt(rows.shape[1])
            state = state * (radius / state.norm())
            for _ in range(40):
                logits = rows @ state + bias
                answer = logits[word].clone()
                logits[word] = -torch.inf
                index = logits.argmax()
                shortfall = float(logits[index] - answer + 2)
                if shortfall < 1e-5:
                    break
                offset = rows[word] - rows[index]
                state += shortfall * offset / offset.square().sum()
                state *= radius / state.norm()
            directions.append(state / state.norm())
        return torch.stack(directions, dim=1)

    @torch.inference_mode()
    def install(self, gallery, labels, host, proposal, protected_slots=(), precomputed=None, gate_inputs=None):
        net = self.exp.model.gpt_neox
        layer = proposal["layer"]
        block = net.layers[layer]
        norm = block.post_attention_layernorm
        entry, out = block.mlp.dense_h_to_4h, block.mlp.dense_4h_to_h
        if precomputed is None:
            old, _, normalized = trace(self.exp, host, layer, read=True)
        else:
            old, normalized = precomputed
        count = len(gallery)
        slots, cost = allocation(old, out.weight, count, method=proposal["allocation"], forbidden=protected_slots)
        repair = reuse(block, old, slots, compensate=proposal["compensate"])
        calibration = normalized if gate_inputs is None else gate_inputs
        normalized_text = (calibration - norm.bias.double()) / norm.weight.double()
        memory = gallery.double() @ self.filters.T
        memory = memory / memory.norm(dim=1, keepdim=True).clamp_min(1e-12)
        rows = memory @ self.filters @ self.pixels.T
        shape_host = normalized_text @ rows.T
        tag_host = normalized_text @ self.mode
        expected = 0.65 * math.sqrt(128 / (1 + 0.65 ** 2))
        separation = expected - tag_host.max()
        if separation <= 0:
            raise ValueError(f"Nonseparable calibration marker at layer {layer}")
        cut = proposal["threshold"]
        # Worst-case calibration bound across every proposed template and natural token.
        slope = max(2.0, float(((shape_host.max(dim=1).values - cut + 1.25) / (expected - tag_host)).max()) * 1.1)
        if not proposal.get("gate", True):
            slope = 0.0
        rows += slope * self.mode
        rows = rows / norm.weight.double()
        sharpness = 16
        bias = -rows @ norm.bias.double() - (cut + slope * expected)
        entry.weight[slots] = (rows * sharpness).float()
        entry.bias[slots] = (bias * sharpness).float()
        dictionary = self.lexical if proposal["dictionary"] == "lexical" else self.dual
        out.weight[:, slots] = (dictionary[:, labels] * (proposal["gain"] / sharpness)).float()
        host_upper = float((shape_host.max(dim=1).values + slope * (tag_host - expected) - cut).max())
        return {"slots": slots.tolist(), "maximum_host_preactivation": host_upper * sharpness,
                "minimum_projected_marker_separation": float(separation), "marker_slope": slope,
                "selected_innovation_sum": float(cost[slots].sum()), **repair}

    @torch.inference_mode()
    def evaluate(self, images, truth, prompt=None):
        model = self.exp.model
        outputs, greedy, odds = [], [], []
        for start in range(0, len(images), 24):
            embedded = self.prefix_inputs(images[start:start + 24], prompt)
            result = model.gpt_neox(inputs_embeds=embedded, use_cache=False).last_hidden_state[:, -1]
            logits = model.embed_out(result)
            label_logits = logits[:, self.digit_ids]
            outputs.extend(label_logits.argmax(dim=1).tolist())
            greedy.extend(logits.argmax(dim=1).tolist())
            odds.extend(label_logits.tolist())
        prediction = torch.tensor(outputs)
        unrestricted = torch.tensor(greedy)
        return {"n": len(truth), "correct": int((prediction == truth).sum()),
                "greedy_correct": int((unrestricted == torch.tensor(self.digit_ids)[truth]).sum()),
                "predictions": outputs, "open_tokens": greedy, "digit_logits": odds}

    @torch.inference_mode()
    def reasoning(self, generated_digits, truths, images=None):
        """Use the same checkpoint as an LM after the visual answer is in text."""
        exp = self.exp
        yes = single_token(exp, " yes")
        no = single_token(exp, " no")
        prompts = [("Is the digit in the image even? Answer yes or no:" if d is None else
                    f"The digit is {d}. Is the digit even? Answer yes or no:") for d in generated_digits]
        found = []
        for i in range(0, len(prompts), 16):
            alternatives = exp.tokenizer(prompts[i:i + 16], add_special_tokens=False).input_ids
            padded = exp.padded(alternatives)
            index = torch.arange(len(alternatives))
            positions = torch.tensor(list(map(len, alternatives))) - 1
            if images is None:
                output = exp.forward(padded).last_hidden_state
            else:
                raster = self.pack(images[i:i + 16])
                embedding = exp.model.gpt_neox.embed_in(padded)
                output = exp.model.gpt_neox(inputs_embeds=torch.cat((raster, embedding), dim=1), use_cache=False).last_hidden_state
                positions += 1
            hidden = output[index, positions]
            found.extend(((hidden @ (exp.model.embed_out.weight[yes] - exp.model.embed_out.weight[no])) > 0).tolist())
        return {"n": len(found), "correct": int((torch.tensor(found) == (truths % 2 == 0)).sum()),
                "yes_predictions": sum(found)}
