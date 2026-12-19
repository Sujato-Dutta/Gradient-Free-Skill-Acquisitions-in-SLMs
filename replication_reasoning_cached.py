"""Run the frozen numerical questions with shared, stock autoregressive KV caches."""

from itertools import islice
from pathlib import Path

from inference import torch
from transformers.cache_utils import DynamicCache

import replication_vision_reasoning as evaluation
from replication_inventory import OUTPUT, digest
from replication_study import accuracy
from pilot import write


class SharedPrefill:
    def __init__(self):
        self.cache = {}
        self.checked = {}

    def forward(self, host, ids, kv=None, embeds=None, save=False):
        if host.name == "datadecide":
            result = host.base(input_ids=ids, input_embeddings=embeds, past_key_values=kv,
                               use_cache=save, output_hidden_states=not save, last_logits_only=save)
            return None if save else result.hidden_states[-1], result.attn_key_values
        initial = None if kv is None else DynamicCache.from_legacy_cache(kv)
        result = host.base(input_ids=ids, inputs_embeds=embeds, past_key_values=initial, use_cache=save)
        cache = result.past_key_values.to_legacy_cache() if save else None
        return result.last_hidden_state, cache

    def remember(self, host, prefix, inputs, keys):
        pending = {key: row for key, row in zip(keys, inputs, strict=True) if key not in self.cache}
        remaining = iter(pending.items())
        while entries := list(islice(remaining, 8)):
            ids = torch.tensor([prefix] * len(entries))
            embeds = None
            if entries[0][1] is not None:
                embeds = torch.cat((torch.stack([row for _, row in entries]), host.input(ids)), dim=1)
                ids = None
            _, cache = self.forward(host, ids, embeds=embeds, save=True)
            for i, (key, _) in enumerate(entries):
                self.cache[key] = tuple((k[i].clone(), v[i].clone()) for k, v in cache)

    def __call__(self, host, cases, labels, choices, packed=None):
        query = host.tokenizer(cases, add_special_tokens=False).input_ids
        prefix = host.tokenizer.encode(evaluation.EXAMPLES, add_special_tokens=False)[:-1]
        n = len(prefix)
        if any(row[:n] != prefix for row in query):
            raise ValueError("Demonstration token prefix differs from full tokenization")
        if packed is None:
            keys, inputs = [None] * len(query), [None] * len(query)
        else:
            inputs = list(packed)
            keys = [row.numpy().tobytes() for row in inputs]
        self.remember(host, prefix, inputs, keys)
        all_logits = []
        for start in range(0, len(query), 16):
            rows = [row[n:] for row in query[start:start + 16]]
            ids = host.padded(rows)
            bundle = [self.cache[key] for key in keys[start:start + len(rows)]]
            cached = []
            for layer in zip(*bundle, strict=True):
                keys_in_layer, values_in_layer = zip(*layer, strict=True)
                cached.append((torch.stack(keys_in_layer), torch.stack(values_in_layer)))
            output, _ = self.forward(host, ids, tuple(cached))
            logits = host.head(output[torch.arange(len(rows)), torch.tensor(list(map(len, rows))) - 1])
            all_logits.append(logits)
        results = torch.cat(all_logits)
        stream = "text" if packed is None else "pixels"
        if stream not in self.checked:
            size = 4
            rows = query[:size]
            ids = host.padded(rows)
            positions = torch.tensor(list(map(len, rows))) - 1
            if packed is None:
                original = host.forward(input_ids=ids)
            else:
                original = host.forward(inputs_embeds=torch.cat((packed[:size], host.input(ids)), dim=1))
                positions += 1
            expected = host.head(original[torch.arange(size), positions])
            torch.testing.assert_close(results[:size], expected, atol=0.002, rtol=0.0003)
            torch.testing.assert_close(results[:size].argmax(dim=1), expected.argmax(dim=1))
            torch.testing.assert_close(results[:size, list(choices)].argmax(dim=1), expected[:, list(choices)].argmax(dim=1))
            self.checked[stream] = float((results[:size] - expected).abs().max())
        ids = torch.tensor(choices)
        return {"greedy": accuracy(results.argmax(dim=1), ids[labels]),
                "choice": accuracy(results[:, ids].argmax(dim=1), labels, choices=True)}


def main():
    import sys

    name = sys.argv[1]
    if name == "datadecide" and "olmo.util" not in sys.modules:
        from replication_olmo_local import narrow_utilities
        narrow_utilities()
    root = OUTPUT / name
    if (root / "vision_reasoning.json").exists():
        print(name, "visual reasoning already evaluated", flush=True)
        return
    scorer = SharedPrefill()
    evaluation.scores = scorer
    sys.argv = [sys.argv[0], "run", "--model", name]
    evaluation.main()
    write(root / "vision_reasoning_cache_check.json", {"partition_max_logit_difference": scorer.checked,
          "frozen_protocol_sha256": digest(evaluation.PROTOCOL), "engine_sha256": digest(Path(__file__))})


if __name__ == "__main__":
    main()
