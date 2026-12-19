"""Retest image-conditioned parity with a scale-aware gate on fresh images."""

import argparse
from pathlib import Path

from inference import CPU_IDS, Experiment, torch
from capacity_pilot import mnist
from capacity_repair import training_replay
from fixed_capacity import bind_joint, host_trace
from pilot import write
from preservation import image_batches, sentence_losses, sequence_batches, text_result
from scope_circuit import carrier_basis
from scope_pilot import hash_file
from validation import ROOT, paired_delta, read, training_bundle, verify_archive
from validation_data import mnist_source, reduced, text_cohort
from validation_extensions import ImagePredicate, mnist_training, open_tokens
from visual_pilot import load_digits, sample


def evaluate(exp, task, images, query, expected):
    tokens, hidden = open_tokens(exp, task.pack(images, query))
    vocabulary = torch.tensor(task.scope.target_tokens)
    choice = (hidden @ exp.model.embed_out.weight[vocabulary].T).argmax(dim=1)
    correct = (tokens == vocabulary[expected]).tolist()
    return {"open_accuracy": sum(correct), "binary_accuracy": int((choice == expected).sum()),
            "correct": correct, "binary": choice.tolist(), "tokens": tokens.tolist()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    args = parser.parse_args()
    verify_archive()
    plan = ROOT / "predicate_forecast.json"
    setup = {"source_sha256": hash_file(Path(__file__)), "cpu_ids": CPU_IDS, "input": "raw pixels and typed even/odd bit",
             "early_write_scale": 0.25, "early_read_inverse_scale": 4, "vote_gain": 18, "emission_multiplier": 4,
             "holdout_seed": 670101, "images": 250, "marker_calibration": "unlabelled train-image lower 10% quantile before the final gate",
             "hypothesis": "accounting for modal LayerNorm drift recovers the effect of the image and query in the final decision"}
    if args.stage == "plan":
        if plan.exists():
            raise FileExistsError("Refusing to replace the visual reasoning forecast")
        write(plan, setup)
        print("Frozen visual predicate forecast", hash_file(plan), flush=True)
        return
    if read(plan) != setup:
        raise ValueError("Visual predicate protocol changed")
    exp = Experiment()
    native = {name: tensor.clone() for name, tensor in exp.model.state_dict().items()}
    basis, _ = carrier_basis(exp)
    scope, vision, _, spec, _ = training_bundle(exp, basis)
    task = ImagePredicate(exp, vision, scope, basis)
    task.voter_gain = setup["vote_gain"]
    train, train_labels = load_digits("optdigits.tra")
    retina, labels = mnist_training()
    all_ids = read(ROOT / "vision_extension.json")["mixed_bank"]
    old, new = (torch.tensor(all_ids[key]) for key in ("optdigits_train_ids", "mnist_train_ids"))
    old_pixels, new_pixels = train[old], reduced(retina[new])
    gallery = torch.cat((old_pixels, new_pixels))
    truth = torch.cat((train_labels[old], labels[new]))
    host = sequence_batches(exp, training_replay())
    programs = task.programs(gallery, truth, spec)
    programs[3]["writes"] *= 0.25
    edge = vision.edge_wires
    programs[4]["rows"] += 3 * (programs[4]["rows"] @ edge) @ edge.T
    stats = {}
    for layer in (3, 4):
        stats[str(layer)] = bind_joint(exp, layer, [programs[layer] | {"also_protect": []}], host)
    training_inputs = task.pack(gallery.repeat(2, 1), torch.cat((torch.ones(len(gallery)), -torch.ones(len(gallery)))))
    block = exp.model.gpt_neox.layers[5]
    _, _, normalized = host_trace(exp, image_batches(training_inputs), 5)
    layernorm = block.post_attention_layernorm
    marker = ((normalized - layernorm.bias.double()) / layernorm.weight.double()) @ vision.mode
    final = programs[5] | {"expected": float(torch.quantile(marker, 0.1)), "writes": 4 * programs[5]["writes"]}
    stats["5"] = bind_joint(exp, 5, [final | {"also_protect": []}], host)
    tests, labels = mnist_source()
    _, _, previous = mnist(40)
    first = torch.tensor(read(ROOT / "forecast.json")["cohorts"]["vision_ids"]["mnist"])
    second = torch.tensor(read(ROOT / "tangent_forecast.json")["holdout"]["mnist_new"])
    chosen = sample(labels, 25, 670101, torch.cat((previous, first, second)))
    pixels = reduced(tests[chosen]).repeat(2, 1)
    half = len(chosen)
    query = torch.cat((torch.ones(half), -torch.ones(half)))
    parity = labels[chosen].repeat(2).remainder(2) == 0
    expected = (parity == (query > 0)).long()
    normal = evaluate(exp, task, pixels, query, expected)
    permuted = torch.randperm(half, generator=torch.Generator().manual_seed(8081))
    shuffled_pixels = pixels[:half][permuted].repeat(2, 1)
    shuffled = evaluate(exp, task, shuffled_pixels, query, expected)
    vote = (task.votes @ torch.tensor([1, -1] * 5, dtype=torch.float64)).float()
    vote /= vote.norm()
    def reverse(_layer, _inputs, outputs):
        state = outputs[0] if isinstance(outputs, tuple) else outputs
        changed = state - 2 * (state @ vote)[..., None] * vote
        return (changed, *outputs[1:]) if isinstance(outputs, tuple) else changed
    handle = exp.model.gpt_neox.layers[4].register_forward_hook(reverse)
    try:
        counterfactual = evaluate(exp, task, pixels, query, 1 - expected)
    finally:
        handle.remove()
    word_ids = torch.tensor(scope.target_tokens)
    tokens = torch.tensor(normal["tokens"])
    both_answered = torch.isin(tokens[:half], word_ids) & torch.isin(tokens[half:], word_ids)
    same_image_flip = int(((tokens[:half] != tokens[half:]) & both_answered).sum())
    active_loss = sentence_losses(exp, text_cohort())
    exp.model.load_state_dict(native)
    original_loss = sentence_losses(exp, text_cohort())
    comparisons = paired_delta(normal["correct"], shuffled["correct"], groups=list(range(half)) * 2)
    result = {"forecast": hash_file(plan), "n": 2 * half, "images": half, "image_ids": chosen.tolist(),
              "normal": normal, "shuffled": shuffled, "vote_reflected_against_opposite_answer": counterfactual,
              "opposite_query_stock_flips": same_image_flip,
              "both_answered": int(both_answered.sum()), "image_grouped_gain_over_shuffled": comparisons,
              "host_perplexity": text_result(active_loss, original_loss), "binding": stats}
    write(ROOT / "predicate_followup.json", result)
    print("Scale-aware visual predicate", normal["open_accuracy"], normal["binary_accuracy"], "of", len(expected),
          "shuffled", shuffled["open_accuracy"], shuffled["binary_accuracy"], flush=True)


if __name__ == "__main__":
    main()
