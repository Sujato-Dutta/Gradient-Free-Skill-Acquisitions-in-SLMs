"""Verify stock execution, activation leakage, and fixed-size checkpoint preservation."""

import json
import random
from pathlib import Path

from inference import CPU_IDS, AutoModelForCausalLM, Experiment, torch

from autonomous_vision import Autonomous, pack_pixels
from interference_data import scope_splits, text_splits
from pilot import write
from preservation import sequence_batches
from scope_circuit import carrier_basis
from scope_pilot import hash_file
from visual_pilot import load_digits


def save_layout(directory, implementation):
    path = Path(directory) / "raw_pixel_layout.json"
    quantized = {"height": 8, "width": 8, "coordinates": implementation.pixels.float().tolist(),
                 "marker": implementation.mode.float().tolist()}
    write(path, quantized)
    return path


@torch.inference_mode()
def main():
    root = Path("results/interference")
    vision = json.loads((root / "vision.json").read_text(encoding="utf-8"))
    exp = Experiment()
    basis, _ = carrier_basis(exp)
    implementation = Autonomous(exp, basis)
    original_head = exp.model.embed_out.weight.clone()
    spec = vision["selected"]["spec"]
    slots = vision["arms"]["selected"]["geometry"]["slots"]
    exp.model = AutoModelForCausalLM.from_pretrained(vision["arms"]["selected"]["checkpoint"], local_files_only=True,
                                                    dtype=torch.float32, attn_implementation="eager").eval()
    layout = save_layout(vision["arms"]["selected"]["checkpoint"], implementation)
    parameter_count = sum(p.numel() for p in exp.model.parameters())
    assert parameter_count == vision["parameters"] and torch.equal(original_head, exp.model.embed_out.weight)
    module = exp.model.gpt_neox.layers[spec["layer"]].mlp.dense_h_to_4h
    max_host, host_tokens, positive_host = float("-inf"), 0, 0
    active = None

    def observe(_module, _args, output):
        nonlocal max_host, host_tokens, positive_host
        relevant = output[active][:, slots]
        max_host = max(max_host, float(relevant.max()))
        host_tokens += len(relevant)
        positive_host += int((relevant > 0).any(dim=1).sum())

    handle = module.register_forward_hook(observe)
    try:
        for kwargs, active in sequence_batches(exp, text_splits()["test"]):
            exp.model.gpt_neox(**kwargs, use_cache=False)
    finally:
        handle.remove()
    images, labels = load_digits("optdigits.tes")
    rows = torch.tensor(vision["fresh_vision_indices"][:100])
    embedded = implementation.pack(images[rows])
    stored_layout = json.loads(layout.read_text(encoding="utf-8"))
    torch.testing.assert_close(embedded, pack_pixels(images[rows], torch.tensor(stored_layout["coordinates"]),
                                                    torch.tensor(stored_layout["marker"])), rtol=0, atol=0)
    outputs = exp.model(inputs_embeds=embedded, use_cache=False).logits[:, -1]
    stored = vision["arms"]["selected"]["vision"]["open_tokens"][:100]
    assert outputs.argmax(dim=1).tolist() == stored
    chunks = []
    for start in range(0, len(embedded), 20):
        inputs = embedded[start:start + 20]
        generated = exp.model.generate(inputs_embeds=inputs, attention_mask=torch.ones(inputs.shape[:2], dtype=torch.long),
                                       max_new_tokens=1, do_sample=False, pad_token_id=0)
        chunks.extend(generated[:, -1].tolist())
    assert chunks == stored
    correct_tokens = torch.tensor(implementation.digit_ids)[labels[rows]]
    genuine = int((torch.tensor(chunks) == correct_tokens).sum())
    # Move the marker to an orthogonal, mean-free lane. The pixel map and input norm stay fixed.
    wrong_mode = embedded + (96 * 0.65 * (basis[:, 8] - implementation.mode)).float()[None, None, :]
    torch.testing.assert_close(wrong_mode.norm(dim=-1), embedded.norm(dim=-1), atol=1e-3, rtol=0)
    cancelled = exp.model(inputs_embeds=wrong_mode, use_cache=False).logits[:, -1]
    native = exp.model.gpt_neox.layers[spec["layer"]].mlp.dense_4h_to_h
    stock = native.weight[:, slots].clone()
    native.weight[:, slots] = 0
    removed = exp.model(inputs_embeds=embedded, use_cache=False).logits[:, -1]
    native.weight[:, slots] = stock
    results = {"cpu_ids": CPU_IDS, "parameters": parameter_count, "bitwise_unembedding_preserved": True,
               "verified_artifact_sha256": hash_file(Path(vision["arms"]["selected"]["checkpoint"]) / "model.safetensors"),
               "stock_generation_n": len(chunks), "stock_generation_correct": genuine,
               "text_host_tokens": host_tokens, "positive_new_activations_on_host_tokens": positive_host,
               "maximum_fresh_host_preactivation": max_host,
               "marker_orthogonalized_open_correct": int((cancelled.argmax(dim=1) == correct_tokens).sum()),
               "template_output_ablation_open_correct": int((removed.argmax(dim=1) == correct_tokens).sum())}
    truth = labels[torch.tensor(vision["fresh_vision_indices"])].tolist()
    autonomous = [int(a == b) for a, b in zip(vision["arms"]["selected"]["vision"]["predictions"], truth, strict=True)]
    gallery = [int(a == b) for a, b in zip(vision["gallery_baseline"]["fresh"]["prediction"], truth, strict=True)]
    rng = random.Random(271)
    ratios = []
    for _ in range(2000):
        indices = rng.choices(range(len(truth)), k=len(truth))
        ratios.append(sum(autonomous[i] for i in indices) / sum(gallery[i] for i in indices))
    ratios.sort()
    results["visual_accuracy_retention_bootstrap95"] = [ratios[50], ratios[1949]]
    replay = json.loads((root / "joint_replay.json").read_text(encoding="utf-8"))
    candidate = replay["variants"]["joint_postcompensated"]
    repacked = replay["image_marker_selection"]
    pool = repacked["available_axes"]
    index = repacked["selected_index"]
    implementation.mode = basis[:, pool[index % len(pool)]] * (-1 if index >= len(pool) else 1)
    save_layout(candidate["checkpoint"], implementation)
    exp.model = AutoModelForCausalLM.from_pretrained(candidate["checkpoint"], local_files_only=True,
                                                    dtype=torch.float32, attn_implementation="eager").eval()
    assert sum(p.numel() for p in exp.model.parameters()) == parameter_count
    assert torch.equal(exp.model.embed_out.weight, original_head)
    matching = next(i for i, digit in enumerate(truth) if candidate["vision"]["open_tokens"][i] == implementation.digit_ids[digit])
    image = implementation.pack(images[torch.tensor([vision["fresh_vision_indices"][matching]])])
    digit = exp.model.generate(inputs_embeds=image, attention_mask=torch.ones((1, 1), dtype=torch.long), max_new_tokens=1,
                               do_sample=False, pad_token_id=0)[0, -1]
    assert int(digit) == implementation.digit_ids[truth[matching]]
    scope = scope_splits()["test"][0]
    prompt = exp.tokenizer(scope.text(), add_special_tokens=False, return_tensors="pt")
    scope_output = exp.model.generate(**prompt, max_new_tokens=1, do_sample=False, pad_token_id=0)[0, -1]
    assert exp.tokenizer.decode(int(scope_output)).strip() == ("True" if scope.truth else "False")
    results["joint_checkpoint"] = {"sha256": hash_file(Path(candidate["checkpoint"]) / "model.safetensors"),
                                   "stock_digit_smoke": int(digit), "stock_scope_smoke": int(scope_output)}
    write(root / "audit.json", results)
    print(results, flush=True)


if __name__ == "__main__":
    main()
