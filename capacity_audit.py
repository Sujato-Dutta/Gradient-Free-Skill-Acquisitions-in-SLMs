"""Verify exported checkpoints and modality-conditioned language on the untouched cohorts."""

import json
from pathlib import Path

from inference import CPU_IDS, AutoModelForCausalLM, Experiment, torch

from capacity_data import fresh_scope, fresh_text
from capacity_pilot import ROOT, scope_score, stats_ratio
from geometric_vision import GeometricVision
from packed_scope import PackedScope
from pilot import write
from preservation import sequence_batches, text_result
from scope_circuit import carrier_basis, single_token
from scope_pilot import Scorer, hash_file
from visual_pilot import load_digits


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))


def write_layouts(checkpoint, vision=None, scope=None, amplitude=4096):
    directory = Path(checkpoint)
    if vision is not None:
        write(directory / "raw_pixel_layout.json", {"height": 8, "width": 8, "coordinates": vision.pixels.float().tolist(),
                                                    "marker": vision.mode.float().tolist()})
    if scope is not None:
        write(directory / "packed_scope_layout.json", {"event_axes": scope.event.tolist(), "boundary_axes": scope.boundary.tolist(),
                                                       "witness": scope.witness.tolist(), "marker": scope.mode.tolist(),
                                                       "events": sorted(scope.events), "begin": scope.begin, "amplitude": amplitude})


def paired_text(first, second):
    def arrays(row):
        return torch.tensor(row["sentence_nll_sum"], dtype=torch.float64), torch.tensor(row["sentence_tokens"])

    report = text_result(arrays(first), arrays(second))
    return {key: report[key] for key in ("ppl_ratio", "paired_ci95")}


def check_generate(model, inputs):
    return model.generate(inputs_embeds=inputs, attention_mask=torch.ones(inputs.shape[:2], dtype=torch.long),
                          max_new_tokens=1, do_sample=False, pad_token_id=0)[:, -1]


def two_image_question(exp, video, images, labels):
    generator = torch.Generator().manual_seed(80642)
    first, second, match = [], [], []
    for i in range(120):
        digit = int(labels[i])
        equals = i % 2 == 0
        candidates = torch.where((labels == digit) == equals)[0]
        candidates = candidates[candidates != i]
        pick = int(candidates[int(torch.randint(len(candidates), (1,), generator=generator))])
        first.append(i)
        second.append(pick)
        match.append(equals)
    model = exp.model
    yes, no = (single_token(exp, word) for word in (" yes", " no"))
    task = "Are the two displayed digits the same? Answer yes or no:"
    question = exp.tokenizer(task, add_special_tokens=False, return_tensors="pt").input_ids
    image_a, image_b = video.pack(images[first]), video.pack(images[second])
    a_pred, b_pred, raw_answers = [], [], []
    outputs = model.embed_out.weight[yes] - model.embed_out.weight[no]
    for i in range(0, len(first), 16):
        a, b = image_a[i:i + 16], image_b[i:i + 16]
        token_part = model.gpt_neox.embed_in(question).expand(len(a), -1, -1)
        combined = torch.cat((a, b, token_part), dim=1)
        raw = model.gpt_neox(inputs_embeds=combined, use_cache=False).last_hidden_state[:, -1]
        raw_answers.extend(((raw @ outputs) > 0).tolist())
        a_pred.extend(check_generate(model, a).tolist())
        b_pred.extend(check_generate(model, b).tolist())
    dictionary = {word: digit for digit, word in enumerate(video.digit_ids)}
    emitted = [(dictionary.get(a, "unknown"), dictionary.get(b, "unknown")) for a, b in zip(a_pred, b_pred)]
    truth = [(int(labels[a]), int(labels[b])) for a, b in zip(first, second)]

    def language(numbers):
        responses = []
        for i in range(0, len(numbers), 16):
            prompts = [f"The first digit is {a} and the second is {b}. {task}" for a, b in numbers[i:i + 16]]
            rows = exp.tokenizer(prompts, add_special_tokens=False).input_ids
            hidden = exp.forward(exp.padded(rows)).last_hidden_state[torch.arange(len(rows)), torch.tensor(list(map(len, rows))) - 1]
            responses.extend(((hidden @ outputs) > 0).tolist())
        return responses

    return {"n": len(match), "same_pairs": sum(match),
            "raw_image_answer_correct": sum(a == b for a, b in zip(raw_answers, match)),
            "emitted_digit_answer_correct": sum(a == b for a, b in zip(language(emitted), match)),
            "oracle_text_answer_correct": sum(a == b for a, b in zip(language(truth), match))}


@torch.inference_mode()
def main():
    v, s, j, design = (load(name) for name in ("vision", "scope", "joint", "design"))
    exp = Experiment()
    original = exp.model.embed_out.weight.clone()
    basis, _ = carrier_basis(exp)
    video, scope = GeometricVision(exp, basis), PackedScope(exp, basis)
    amplitude = design["scope_selected"]["amplitude"]
    chosen = j["coallocated"]
    write_layouts(v["joint"]["checkpoint"], vision=video)
    write_layouts(s["scope"]["checkpoint"], scope=scope, amplitude=amplitude)
    write_layouts(chosen["checkpoint"], vision=video, scope=scope, amplitude=amplitude)
    exp.model = AutoModelForCausalLM.from_pretrained(chosen["checkpoint"], local_files_only=True,
                                                    dtype=torch.float32, attn_implementation="eager").eval()
    assert exp.model.num_parameters() == j["parameter_count"] and torch.equal(exp.model.embed_out.weight, original)
    truth_scope = fresh_scope()
    imgs, labels = load_digits("optdigits.tes")
    vision_indices = torch.tensor(v["optdigits_indices"])
    test, gold = imgs[vision_indices], labels[vision_indices]
    input_scope = scope.pack(truth_scope[:64], amplitude)
    generated = check_generate(exp.model, input_scope).tolist()
    assert generated == chosen["scope"]["open_tokens"][:64]
    input_vision = video.pack(test[:64])
    new_digits = check_generate(exp.model, input_vision).tolist()
    assert new_digits == chosen["visual"]["open_tokens"][:64]
    leakage = {}
    natural = sequence_batches(exp, fresh_text()[0])
    for mode_index, name in enumerate(("scope", "vision")):
        counts = {}
        for layer in (4, 5):
            slots = chosen["installation"][str(layer)]["programs"][mode_index]["slots"]
            block = exp.model.gpt_neox.layers[layer].mlp.dense_h_to_4h
            maximum, positive = float("-inf"), 0
            valid = None

            def gate_check(_module, _args, result):
                nonlocal maximum, positive
                activation = result[valid][:, slots]
                maximum = max(maximum, float(activation.max()))
                positive += int((activation > 0).any(dim=1).sum())

            handle = block.register_forward_hook(gate_check)
            try:
                for kwargs, valid in natural:
                    exp.model.gpt_neox(**kwargs, use_cache=False)
            finally:
                handle.remove()
            counts[str(layer)] = {"max_natural_preactivation": maximum, "tokens_with_positive_activity": positive}
        leakage[name] = counts
    frames = torch.tensor([int(row.truth) for row in truth_scope])
    boolean_map = {token: i for i, token in enumerate(scope.target_tokens)}
    if s["old_scope"]["open_vocab_correct"] == len(truth_scope):
        baseline = frames.tolist()
    else:
        baseline = [boolean_map.get(token, -1) for token in s["old_scope"]["open_tokens"]] if "open_tokens" in s["old_scope"] else None
    ordinary = scope_score(Scorer(exp), truth_scope[:128])
    report = {"cpu_ids": CPU_IDS, "stock_generated_scope_64": generated, "stock_generated_vision_64": new_digits,
              "checkpoint_sha256": hash_file(Path(chosen["checkpoint"]) / "model.safetensors"),
              "bitwise_unembedding_preserved": True, "template_leakage": leakage,
              "joint_stock_text_scope_128": ordinary, "joint_two_image_question": two_image_question(exp, video, test, gold),
              "vision_host_comparison": {k: paired_text(v["joint"]["text"], v[k]["text"]) for k in ("conditional", "activation", "magnitude")},
              "scope_host_comparison": {k: paired_text(s["scope"]["text"], s[k]["text"]) for k in ("scope_singleton", "scope_energy")},
              "joint_host_comparison": paired_text(chosen["text"], j["sequential"]["text"]),
              "joint_vs_isolated_vision": stats_ratio(chosen["visual"]["predictions"], v["joint"]["clean"]["predictions"], gold)}
    if baseline is not None:
        joint_pred = [boolean_map.get(token, -1) for token in chosen["scope"]["open_tokens"]]
        report["scope_retention"] = stats_ratio(joint_pred, baseline, frames)
        isolated = [boolean_map.get(token, -1) for token in s["scope"]["open_tokens"]]
        report["isolated_scope_retention"] = stats_ratio(isolated, baseline, frames)
    write(ROOT / "audit.json", report)
    print(report["joint_two_image_question"], report["vision_host_comparison"], report["joint_host_comparison"], flush=True)


if __name__ == "__main__":
    main()
