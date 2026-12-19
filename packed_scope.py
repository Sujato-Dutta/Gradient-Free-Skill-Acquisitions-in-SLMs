"""Move the existing bounded scope operation into two conditionally active MLP blocks."""

import math

from inference import torch

from autonomous_vision import Autonomous
from fixed_capacity import gate_install, host_trace
from scope_circuit import single_token
from scope_compact import Compact


COUNT_LIMIT = 16
EVENT_SLOTS = 24


def pack_lexical_stream(token_rows, events, begin, event_axes, boundary_axes, witness, mode, amplitude, reverse=False):
    packed = torch.zeros((len(token_rows), 128), dtype=torch.float64)
    for i, tokens in enumerate(token_rows):
        symbols = [token for token in tokens if token in events or token == begin]
        if len(symbols) > event_axes.shape[1] or symbols.count(begin) != 1:
            raise ValueError("The bounded scope input requires one opening marker and at most 24 lexical events")
        if reverse:
            symbols = list(reversed(symbols))
        for position, token in enumerate(symbols):
            packed[i] += boundary_axes[:, position] if token == begin else event_axes[:, position]
    packed += witness
    packed /= packed.norm(dim=1, keepdim=True)
    packed += 0.65 * mode
    return (amplitude * packed.float()).unsqueeze(1)


class PackedScope:
    def __init__(self, exp, basis):
        self.exp = exp
        layout = Autonomous(exp, basis)
        self.event = layout.pixels[:, :EVENT_SLOTS]
        self.boundary = layout.pixels[:, EVENT_SLOTS:2 * EVENT_SLOTS]
        self.witness = layout.pixels[:, 2 * EVENT_SLOTS]
        self.mode = basis[:, 8]
        self.count, self.scale = basis[:, 6], basis[:, 7]
        self.fold_count, self.fold_scale = basis[:, 4], basis[:, 5]
        self.events = {single_token(exp, word) for word in (" not", " false", " False")}
        self.begin = single_token(exp, " @@")
        self.target_tokens = [single_token(exp, word) for word in (" False", " True")]
        true_false, _ = Compact(exp, basis).lexical_directions()
        self.directions = list(reversed(true_false))

    def pack(self, rows, amplitude, scramble=False):
        texts = self.exp.tokenizer([row.text() for row in rows], add_special_tokens=False).input_ids
        return pack_lexical_stream(texts, self.events, self.begin, self.event, self.boundary, self.witness,
                                   self.mode, amplitude, reverse=scramble)

    def programs(self, level, emission, compact=False):
        bounds = torch.stack([self.event[:, j + 1:].sum(dim=1) + (COUNT_LIMIT + 3) *
                              (self.boundary[:, j] - self.witness) for j in range(EVENT_SLOTS)])
        reads = torch.cat((bounds, self.witness[None]), dim=0)
        writing = torch.cat((self.count.repeat(EVENT_SLOTS, 1), self.scale[None]), dim=0) * level
        second, out = [], []
        if compact:
            difference = self.directions[0] - self.directions[1]
            second.append(self.scale)
            out.append(self.directions[1] * emission)
            for number in range(COUNT_LIMIT):
                for offset, sign in ((0.25, 1), (0.75, -1)):
                    second.append(self.count - (number + offset) * self.scale)
                    out.append(difference * (2 * (-1) ** number * sign * emission))
        else:
            for number in range(COUNT_LIMIT + 1):
                for offset, sign in ((-0.58, 1), (-0.25, -1), (0.25, -1), (0.58, 1)):
                    second.append(self.count - (number + offset) * self.scale)
                    out.append(self.directions[1 - number % 2] * emission * sign)
        second, out = torch.stack(second), torch.stack(out)
        expected = 0.65 * math.sqrt(128 / (1 + 0.65 ** 2))
        return ({"rows": reads, "thresholds": torch.zeros(len(reads), dtype=torch.float64), "writes": writing,
                 "marker": self.mode, "sharpness": 28},
                {"rows": second, "thresholds": torch.zeros(len(second), dtype=torch.float64), "writes": out,
                 "marker": self.mode, "expected": expected, "sharpness": 900})

    def install(self, host, method, amplitude, level, emission, protected=None, compact=False):
        first, second = self.programs(level, emission, compact)
        layer4 = gate_install(self.exp, 4, **first, host=host_trace(self.exp, host, 4), method=method)
        layer5 = gate_install(self.exp, 5, **second, host=host_trace(self.exp, host, 5), method=method, forbidden=protected or [])
        return {"4": layer4, "5": layer5, "amplitude": amplitude}

    def folded_programs(self, level, middle_gain, emission):
        """An even-width reflection preserves integer parity and reduces late slot demand."""
        first, _ = self.programs(level, emission, compact=True)
        middle_axes = torch.stack((self.count, self.count - 4 * self.scale,
                                   self.count - 8 * self.scale, self.count - 12 * self.scale, self.scale))
        middle_writes = torch.stack((self.fold_count, -2 * self.fold_count, 2 * self.fold_count,
                                     -2 * self.fold_count, self.fold_scale)) * middle_gain
        middle = {"rows": middle_axes, "thresholds": torch.zeros(5, dtype=torch.float64), "writes": middle_writes,
                  "marker": self.mode, "sharpness": 900}
        last_axes, last_writes = [self.fold_scale], [self.directions[1] * emission]
        direction = (self.directions[0] - self.directions[1]) * (2 * emission)
        for count in range(4):
            for offset, sign in ((0.25, 1), (0.75, -1)):
                last_axes.append(self.fold_count - (count + offset) * self.fold_scale)
                last_writes.append(direction * ((-1) ** count * sign))
        last = {"rows": torch.stack(last_axes), "thresholds": torch.zeros(9, dtype=torch.float64),
                "writes": torch.stack(last_writes), "marker": self.mode, "sharpness": 900}
        return {3: first, 4: middle, 5: last}

    @torch.inference_mode()
    def evaluate(self, rows, amplitude, scramble=False):
        inputs = self.pack(rows, amplitude, scramble=scramble)
        answer = torch.tensor([int(row.truth) for row in rows])
        tokens, winners = [], []
        for i in range(0, len(rows), 32):
            state = self.exp.model.gpt_neox(inputs_embeds=inputs[i:i + 32], use_cache=False).last_hidden_state[:, -1]
            logits = self.exp.model.embed_out(state)
            tokens.extend(logits.argmax(dim=1).tolist())
            winners.extend(logits[:, self.target_tokens].argmax(dim=1).tolist())
        return {"correct": int((torch.tensor(winners) == answer).sum()),
                "greedy_correct": int((torch.tensor(tokens) == torch.tensor(self.target_tokens)[answer]).sum()),
                "n": len(rows), "open_tokens": tokens, "predictions": winners}
