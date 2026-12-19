"""Stock GPT-NeoX inference with sparse scoring and optional causal diagnostics."""

import itertools
import os
from dataclasses import dataclass


def limit_cpu():
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))[:2]
        os.sched_setaffinity(0, allowed)
        return allowed
    if os.name == "nt":
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        process = kernel.GetCurrentProcess()
        mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(process, ctypes.byref(mask), ctypes.byref(system_mask)):
            raise ctypes.WinError(ctypes.get_last_error())
        allowed = [i for i in range(ctypes.sizeof(mask) * 8) if mask.value & (1 << i)][:2]
        if not kernel.SetProcessAffinityMask(process, sum(1 << i for i in allowed)):
            raise ctypes.WinError(ctypes.get_last_error())
        return allowed
    raise RuntimeError("CPU affinity is unavailable on this platform")


CPU_IDS = limit_cpu()
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[variable] = str(len(CPU_IDS))
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fetch_assets import ASSETS

torch.set_num_threads(len(CPU_IDS))
torch.set_num_interop_threads(1)


@dataclass(frozen=True)
class EncodedPair:
    good: tuple
    bad: tuple
    common: int
    group: str
    subject: int = -1
    distractor: int = -1
    subject_number: int = -1
    distractor_number: int = -1


class Experiment:
    def __init__(self):
        self.model = AutoModelForCausalLM.from_pretrained(
            ASSETS / "model", local_files_only=True, dtype=torch.float32, attn_implementation="eager",
        ).eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(ASSETS / "model", local_files_only=True)

    def encode(self, pairs, sentences=False):
        if sentences:
            texts = [text for good, bad, _ in pairs for text in (good, bad)]
        else:
            texts = [pair.prefix.strip() + " " + word.strip() for pair in pairs for word in (pair.good, pair.bad)]
        tokens = self.tokenizer(texts, return_offsets_mapping=True, add_special_tokens=False)
        encoded = []
        for i, pair in enumerate(pairs):
            good, bad = (tuple(tokens.input_ids[2 * i + j]) for j in range(2))
            if sentences:
                good, bad = (0,) + good, (0,) + bad
            common = sum(1 for _ in itertools.takewhile(lambda ab: ab[0] == ab[1], zip(good, bad)))
            if common == 0:
                good, bad, common = (0,) + good, (0,) + bad, 1
            if sentences:
                encoded.append(EncodedPair(good, bad, common, pair[2]))
            else:
                offsets = tokens.offset_mapping[2 * i][:common]
                if pair.prefix.strip() and (not offsets or offsets[-1][1] < len(pair.prefix.strip())):
                    raise ValueError(f"Expected the first difference after the shared prefix: {pair}")
                coordinates = [next((j for j, (a, b) in enumerate(offsets) if a <= char < b), -1)
                               for char in (pair.subject, pair.distractor)]
                encoded.append(EncodedPair(good, bad, common, pair.group, *coordinates,
                                           pair.subject_number, pair.distractor_number))
        return encoded

    @staticmethod
    def padded(rows):
        length = max(map(len, rows))
        return torch.tensor([list(row) + [0] * (length - len(row)) for row in rows])

    def forward(self, tokens, **kwargs):
        return self.model.gpt_neox(tokens, use_cache=False, **kwargs)

    @torch.inference_mode()
    def score(self, pairs, batch_size=24, oracle=None, trace=False):
        margins, traces = [], []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            # A shared prefix is enough when both answers consist of one divergent token.
            if all(len(row.good) == len(row.bad) == row.common + 1 for row in batch):
                tokens = self.padded([row.good[:row.common] for row in batch])
                remove = self.oracle_hook(batch, tokens, *oracle) if oracle is not None else None
                try:
                    output = self.forward(tokens, output_attentions=trace)
                finally:
                    if remove is not None:
                        remove.remove()
                index = torch.arange(len(batch))
                positions = torch.tensor([row.common - 1 for row in batch])
                hidden = output.last_hidden_state[index, positions]
                differences = self.model.embed_out.weight[[row.good[-1] for row in batch]]
                differences = differences - self.model.embed_out.weight[[row.bad[-1] for row in batch]]
                margins.extend((hidden * differences).sum(dim=1).tolist())
                if trace:
                    subject = torch.tensor([row.subject for row in batch])
                    distractor = torch.tensor([row.distractor for row in batch])
                    traces.append(torch.stack([
                        torch.stack([attention[index, :, positions, position] for position in (subject, distractor)], dim=-1)
                        for attention in output.attentions
                    ], dim=1))
                continue
            if trace or oracle is not None:
                raise ValueError("Head diagnostics require diverging one-token alternatives")
            alternatives = [(row.common, ids) for row in batch for ids in (row.good, row.bad)]
            tokens = self.padded([ids for _, ids in alternatives])
            hidden = self.forward(tokens).last_hidden_state
            row_index, positions, targets = [], [], []
            for index, (common, ids) in enumerate(alternatives):
                for position in range(common, len(ids)):
                    row_index.append(index)
                    positions.append(position - 1)
                    targets.append(ids[position])
            if not targets:
                margins.extend([0.0] * len(batch))
                continue
            scores = torch.zeros(len(alternatives))
            for offset in range(0, len(targets), 128):
                segment = slice(offset, offset + 128)
                logits = self.model.embed_out(hidden[row_index[segment], positions[segment]])
                targets_slice = torch.tensor(targets[segment])
                selected = logits.gather(1, targets_slice[:, None])[:, 0] - torch.logsumexp(logits, dim=1)
                scores.index_add_(0, torch.tensor(row_index[segment]), selected)
            margins.extend((scores[0::2] - scores[1::2]).tolist())
        return torch.tensor(margins), torch.cat(traces) if trace else None

    def oracle_hook(self, batch, tokens, layer, head, source):
        block = self.model.gpt_neox.layers[layer]
        heads = self.model.config.num_attention_heads
        width = self.model.config.hidden_size // heads
        batch_index = torch.arange(len(batch))
        positions = [getattr(row, source) for row in batch]
        targets = [row.common - 1 for row in batch]
        values = None

        def capture(_module, _inputs, projected):
            nonlocal values
            qkv = projected.view(*tokens.shape, heads, 3, width)
            values = qkv[batch_index, positions, head, 2]

        def patch(_module, inputs):
            changed = inputs[0].clone()
            changed[batch_index, targets, head * width:(head + 1) * width] = values
            return (changed,)

        capture_handle = block.attention.query_key_value.register_forward_hook(capture)
        patch_handle = block.attention.dense.register_forward_pre_hook(patch)

        class Hooks:
            @staticmethod
            def remove():
                capture_handle.remove()
                patch_handle.remove()

        return Hooks()
