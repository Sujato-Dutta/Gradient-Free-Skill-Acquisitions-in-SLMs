"""Native VLM diagnostic with frozen MNIST splits and a donor-state exchange."""

import argparse
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


PROMPTS = {
    "fit": ("What single digit is shown? Respond with just the digit.",),
    "development": (
        "Which numeral is written here? Give one digit only.",
        "Ignore the picture. What color is fresh grass? Give one word.",
    ),
    "test": (
        "Transcribe the handwritten number as one digit.",
        "Read the mark. Return just its numerical identity.",
        "Ignoring the image, what animal says moo? Give one word.",
        "The picture is irrelevant. What color is a ripe banana? Give one word.",
    ),
}
EXPECTED_TEXT = {"development": ("green",), "test": ("cow", "yellow")}


def cohort(root):
    ash = root / "t10k-images-idx3-ubyte.gz"
    lab = root / "t10k-labels-idx1-ubyte.gz"
    pixels = np.frombuffer(gzip.decompress(ash.read_bytes())[16:], dtype=np.uint8).reshape(-1, 28, 28)
    labels = np.frombuffer(gzip.decompress(lab.read_bytes())[8:], dtype=np.uint8)
    rng = np.random.default_rng(41031)
    order = [rng.permutation(np.flatnonzero(labels == k)) for k in range(10)]
    split = {name: np.concatenate([x[a:b] for x in order])
             for name, a, b in (("fit", 0, 4), ("development", 4, 8), ("test", 8, 20))}
    return pixels, labels, split


def collect_layers(model):
    candidates = (model.model, getattr(model.model, "language_model", None))
    for container in candidates:
        if container is not None and hasattr(container, "layers"):
            return container.layers
    raise RuntimeError("Could not locate Qwen2.5-VL text decoder blocks")


def change_output(output, position, delta):
    original = output[0] if isinstance(output, tuple) else output
    result = original.clone()
    result[:, position] += delta.to(result)
    return (result, *output[1:]) if isinstance(output, tuple) else result


@contextmanager
def hooks(layers, indexes, position, perturbation):
    vectors = {}

    def take(i):
        def capture(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            vectors[i] = hidden[0, position].float().cpu()
            if perturbation is not None and i == perturbation[0]:
                return change_output(output, position, perturbation[1])
        return capture

    handles = [layers[i].register_forward_hook(take(i)) for i in indexes]
    try:
        yield vectors
    finally:
        for handle in handles:
            handle.remove()


class Probe:
    def __init__(self, checkpoint, device):
        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            checkpoint, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).eval().to(device)
        self.layers = collect_layers(self.model)
        n = len(self.layers)
        self.indexes = tuple(n * k // 4 - 1 for k in (1, 2, 3))
        self.device = device
        self.image_token = self.model.config.image_token_id

    def encode(self, raw, row_id, question):
        ink = Image.fromarray(raw).resize((112, 112), Image.Resampling.BICUBIC)
        backgrounds = ((255, 255, 255), (245, 247, 229), (230, 246, 242), (254, 238, 238))
        hue = backgrounds[row_id % len(backgrounds)]
        rgb = ImageOps.colorize(ink, black=hue, white=(30, 30, 35))
        image = Image.new("RGB", (168, 168), hue)
        image.paste(rgb, (28, 28))
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        text = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        position = torch.nonzero(inputs["input_ids"][0] == self.image_token).flatten()
        if not len(position):
            raise ValueError("No image-token position found")
        return inputs, int(position[-1])

    @torch.inference_mode()
    def forward(self, encoded, perturbation=None):
        inputs, position = encoded
        with hooks(self.layers, self.indexes, position, perturbation) as states:
            result = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
        return result, states

    def text(self, logits):
        return self.processor.tokenizer.decode([int(logits.argmax())]).strip().lower().strip(".")


def divergence(base, counterfactual):
    p, q = (v.double().log_softmax(-1) for v in (base, counterfactual))
    m = torch.logaddexp(p, q) - np.log(2)
    return float(((p.exp() * (p - m) + q.exp() * (q - m)).sum() * 0.5).clamp_min(0))


def score(probe, raw, labels, ids, basis, names, layers):
    clean = {int(i): probe.forward(probe.encode(raw[i], i, names[0]))[1] for i in ids}
    rng = torch.Generator().manual_seed(72041)
    by_class = {k: [int(i) for i in ids if labels[i] == k] for k in range(10)}
    result = []
    for i in ids:
        label = int(labels[i])
        position = by_class[label].index(int(i))
        alternate = (label + 3) % 10
        donors = {"different": by_class[alternate][position],
                  "same": by_class[label][(position + 1) % len(by_class[label])]}
        for prompt_id, prompt in enumerate(names):
            encoded = probe.encode(raw[i], i, prompt)
            original, trace = probe.forward(encoded)
            entry = {"id": int(i), "label": label, "target_donor": alternate, "prompt": prompt_id,
                     "native": probe.text(original), "layers": {}}
            for layer in layers:
                u = basis[layer]
                delta = {key: u @ (u.T @ (clean[donor][layer] - trace[layer])) for key, donor in donors.items()}
                seed_direction = torch.randn(delta["different"].shape, generator=rng)
                delta["random"] = torch.nn.functional.normalize(seed_direction, dim=0) * delta["different"].norm()
                entry["layers"][layer] = {}
                for mode, change in delta.items():
                    after, _ = probe.forward(encoded, (layer, change))
                    entry["layers"][layer][mode] = {"top": probe.text(after), "js": divergence(original, after),
                                                     "delta_l2": float(change.norm())}
            result.append(entry)
    return result


def report(rows, layer, prompt_count, expected):
    relevant = [r for r in rows if r["prompt"] < prompt_count]
    unrelated = [r for r in rows if r["prompt"] >= prompt_count]
    return {
        "native_relevant_correct": float(np.mean([r["native"] == str(r["label"]) for r in relevant])),
        "native_unrelated_correct": float(np.mean([r["native"] == expected[r["prompt"]-prompt_count] for r in unrelated])),
        "controls": {
            key: {"relevant_donor_follow": float(np.mean([r["layers"][layer][key]["top"] == str(r["target_donor"]) for r in relevant])),
                  "relevant_js": float(np.mean([r["layers"][layer][key]["js"] for r in relevant])),
                  "unrelated_js": float(np.mean([r["layers"][layer][key]["js"] for r in unrelated])),
                  "unrelated_correct": float(np.mean([r["layers"][layer][key]["top"] == expected[r["prompt"]-prompt_count] for r in unrelated]))}
            for key in ("different", "same", "random")
        },
    }


def main(args):
    started = time.perf_counter()
    raw, labels, split = cohort(args.mnist)
    probe = Probe(args.checkpoint, "cuda")
    print("Loaded pinned Qwen checkpoint. Candidate text layers:", probe.indexes, flush=True)
    fit = {int(i): probe.forward(probe.encode(raw[i], i, PROMPTS["fit"][0]))[1] for i in split["fit"]}
    basis = {}
    for layer in probe.indexes:
        means = torch.stack([torch.stack([v[layer] for i, v in fit.items() if labels[i] == k]).mean(0) for k in range(10)])
        _, _, vh = torch.linalg.svd(means - means.mean(0), full_matrices=False)
        basis[layer] = vh[:9].T
    dev = score(probe, raw, labels, split["development"], basis, PROMPTS["development"], probe.indexes)
    reports = {i: report(dev, i, 1, EXPECTED_TEXT["development"]) for i in probe.indexes}
    print("Development", json.dumps(reports), flush=True)

    def specificity(i):
        arms = reports[i]["controls"]
        return arms["different"]["relevant_donor_follow"] - max(
            arms["same"]["relevant_donor_follow"], arms["random"]["relevant_donor_follow"]
        )

    selected = max(probe.indexes, key=lambda i: (specificity(i), -i))
    eligible = reports[selected]["native_relevant_correct"] >= 0.75 and specificity(selected) >= 0.20
    result = {"checkpoint": str(args.checkpoint), "seed": 41031, "prompts": PROMPTS,
              "split_ids": {k: v.tolist() for k, v in split.items()}, "development": reports,
              "selected_layer": selected, "development_rows": dev, "eligible": eligible}
    if eligible:
        progress = args.output.with_suffix(".development.json")
        with progress.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        heldout = score(probe, raw, labels, split["test"], basis, PROMPTS["test"], [selected])
        result |= {"test": report(heldout, selected, 2, EXPECTED_TEXT["test"]), "test_rows": heldout}
    result["runtime_sec"] = time.perf_counter() - started
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("mnist", type=Path)
    parser.add_argument("output", type=Path)
    main(parser.parse_args())
