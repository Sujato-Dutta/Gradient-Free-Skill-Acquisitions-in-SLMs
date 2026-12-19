"""Fixed-budget visual transfer, image-conditioned predicates, and a bilinear circuit."""

import argparse
import gzip
import math
import struct
from datetime import datetime, timezone
from pathlib import Path

from inference import CPU_IDS, Experiment, torch
from capacity_repair import training_replay
from fixed_capacity import bind_joint
from preservation import image_batches, sentence_losses, sequence_batches, text_result
from pilot import write
from scope_circuit import carrier_basis
from scope_pilot import hash_file
from validation import ROOT, paired_delta, read, training_bundle, verify_archive
from validation_data import DATA, digit_cohorts, reduced, scope_cohort, text_cohort, verify_data
from visual_pilot import load_digits, sample


DOT_AMPLITUDE = 4096
PREDICATE_AMPLITUDE = 2048
MARKER = 0.65
SIGMA = math.sqrt((1 + MARKER ** 2) / 128)
DOT_STEPS = (1.0, 0.5)
CANONICAL_MNIST = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
}


def mnist_training():
    payload = []
    for name, digest in CANONICAL_MNIST.items():
        path = DATA / "mnist_canonical" / name
        if hash_file(path) != digest:
            raise ValueError(f"MNIST transport failure for {name}")
        payload.append(gzip.decompress(path.read_bytes()))
    images, labels = payload
    if struct.unpack_from(">4I", images) != (2051, 60000, 28, 28) or struct.unpack_from(">2I", labels) != (2049, 60000):
        raise ValueError("Unexpected canonical MNIST train IDX headers")
    return (torch.frombuffer(bytearray(images[16:]), dtype=torch.uint8).view(60000, 1, 28, 28),
            torch.frombuffer(bytearray(labels[8:]), dtype=torch.uint8).long())


def rowspec(reads, writes, marker, *, thresholds=None, sharpness=100, expected=None):
    if thresholds is None:
        thresholds = torch.zeros(len(reads), dtype=torch.float64)
    spec = {"rows": reads, "thresholds": thresholds, "writes": writes, "marker": marker, "sharpness": sharpness}
    if expected is not None:
        spec["expected"] = expected
    return spec


@torch.inference_mode()
def open_tokens(exp, embeddings):
    tokens, states = [], []
    for group in embeddings.split(24):
        activation = exp.model.gpt_neox(inputs_embeds=group, use_cache=False).last_hidden_state[:, -1]
        states.append(activation)
        tokens.append(exp.model.embed_out(activation).argmax(dim=1))
    return torch.cat(tokens), torch.cat(states)


class DotProduct:
    """Evaluate the sign of a·b via a piecewise-linear square and polarization."""

    def __init__(self, vision, scope, basis):
        self.coords = vision.pixels[:, :6]
        self.witness = vision.pixels[:, 6]
        self.mode = basis[:, 9]
        self.accumulator = basis[:, 3]
        self.scope = scope

    def pack(self, vectors):
        scaled = vectors.double() / math.sqrt(6)
        witness = (1 - scaled.square().sum(dim=1, keepdim=True)).clamp_min(0).sqrt()
        payload = scaled @ self.coords.T + witness * self.witness + MARKER * self.mode
        return (DOT_AMPLITUDE * payload.float()).unsqueeze(1)

    def programs(self, step):
        reads, thresholds, writes = [], [], []
        for dim in range(3):
            for sign in (1, -1):
                coord = (self.coords[:, dim] + sign * self.coords[:, dim + 3]) * (SIGMA * math.sqrt(6))
                for knot in range(round(2 / step)):
                    gain = 48 * sign * step * (1 if knot == 0 else 2) / 4
                    for side in (1, -1):
                        reads.append(side * coord)
                        thresholds.append(-knot * step)
                        writes.append(gain * self.accumulator)
        early = rowspec(torch.stack(reads), torch.stack(writes), self.mode,
                        thresholds=torch.tensor(thresholds, dtype=torch.float64))
        late = rowspec(torch.stack((-self.accumulator, self.accumulator)),
                       torch.stack(self.scope.directions) * 120000, self.mode, sharpness=500)
        return {4: early, 5: late}

    def vectors(self):
        rng = torch.Generator().manual_seed(821410)
        flat = torch.rand((512, 6), generator=rng, dtype=torch.float64) * 2 - 1
        surface = (torch.randint(0, 2, (256, 6), generator=rng).double() * 2 - 1) * (
            0.65 + 0.35 * torch.rand((256, 6), generator=rng, dtype=torch.float64))
        return {"uniform": flat, "corners": surface}


def covering_gallery(vision, images, labels, ids, per_class):
    """Pick an input-space medoid and a deterministic farthest-point cover per digit."""
    pixels = images.double()
    raw = pixels @ vision.literal.T
    edges = (pixels @ vision.haar.T).abs()
    geometry = torch.nn.functional.normalize(torch.cat((raw, 0.9 * edges), dim=1), dim=1)
    chosen = []
    for digit in range(10):
        candidates = ids[labels[ids] == digit]
        features = geometry[candidates]
        distance = torch.cdist(features, features)
        available = torch.ones(len(candidates), dtype=torch.bool)
        incumbent = int(distance.sum(dim=0).argmin())
        nearest = torch.full((len(candidates),), torch.inf, dtype=distance.dtype)
        for _ in range(per_class):
            chosen.append(candidates[incumbent])
            available[incumbent] = False
            nearest = torch.minimum(nearest, distance[incumbent])
            incumbent = int(nearest.masked_fill(~available, -torch.inf).argmax())
    return torch.stack(chosen)


class ImagePredicate:
    """Compute parity evidence from internal digit votes and a supplied question polarity."""

    def __init__(self, exp, vision, scope, basis):
        self.exp, self.vision, self.scope = exp, vision, scope
        one = torch.full((128, 1), 1 / math.sqrt(128), dtype=basis.dtype)
        full, _, _ = torch.linalg.svd(torch.cat((one, basis, vision.pixels, vision.edge_wires), dim=1), full_matrices=True)
        self.votes, self.question = full[:, 92:102], full[:, 102]
        self.voter_gain = 9
        self.radius = 0.35

    def pack(self, raw, query):
        pixel = torch.nn.functional.normalize(raw.double(), dim=1) @ self.vision.pixels.T
        pixel *= math.sqrt(1 - self.radius ** 2)
        payload = pixel + MARKER * self.vision.mode + self.radius * query.double()[:, None] * self.question
        return (PREDICATE_AMPLITUDE * payload.float()).unsqueeze(1)

    def programs(self, gallery, labels, spec):
        vision = self.vision
        scale = PREDICATE_AMPLITUDE / 96
        shrink = math.sqrt(1 - self.radius ** 2)
        early, recognize = vision.programs(gallery, labels, spec)
        early["rows"] = early["rows"] / shrink
        early["writes"] = early["writes"] * scale
        filters = vision.literal @ vision.pixels.T * (1 / shrink)
        extract = torch.cat((filters, spec["strength"] * vision.sigma / 4 * vision.edge_wires.T))
        raw = gallery.double() @ vision.literal.T
        edge = (gallery.double() @ vision.haar.T).abs() * spec["strength"]
        recognize["rows"] = torch.nn.functional.normalize(torch.cat((raw, edge), dim=1), dim=1) @ extract
        recognize["writes"] = self.votes[:, labels].T * self.voter_gain
        vote = self.votes @ torch.tensor([1, -1] * 5, dtype=torch.float64)
        reference = self.question - (self.radius / MARKER) * vision.mode
        reverse = -self.question - (self.radius / MARKER) * vision.mode
        axes = torch.stack((-vote + 7 * reference, vote + 7 * reference,
                            vote + 7 * reverse, -vote + 7 * reverse))
        outcomes = torch.stack(self.scope.directions * 2) * 175000
        decide = rowspec(axes, outcomes, vision.mode, sharpness=160)
        return {3: early, 4: recognize, 5: decide}


def evaluate_dot(exp, task, vectors, step):
    result = {}
    for name, points in vectors.items():
        left, right = points[:, :3], points[:, 3:]
        truth = (left * right).sum(dim=1)
        threshold = 3 * step ** 2 / 16
        valid = truth.abs() > threshold
        register = []
        def capture(_layer, _args, state):
            tensor = state[0] if isinstance(state, tuple) else state
            register.extend((tensor[:, -1].double() @ task.accumulator).tolist())
        observer = exp.model.gpt_neox.layers[4].register_forward_hook(capture)
        try:
            tokens, hidden = open_tokens(exp, task.pack(points))
        finally:
            observer.remove()
        targets = torch.tensor(task.scope.target_tokens)
        expected = targets[(truth > 0).long()]
        choice = (hidden @ exp.model.embed_out.weight[targets].T).argmax(dim=1)
        correct = tokens == expected
        result[name] = {"n": len(points), "open": int(correct.sum()), "binary": int((choice == (truth > 0)).sum()),
                        "outside_ideal_error_band_n": int(valid.sum()), "outside_ideal_error_band_open": int(correct[valid].sum()),
                        "predictions": tokens.tolist(), "correct": correct.tolist(), "dot_product": truth.tolist(),
                        "raw_accumulator": register}
    return result


def dot_approximation_report(scores, knockout, step):
    result = {}
    for key, row in scores.items():
        prediction = (torch.tensor(row["raw_accumulator"], dtype=torch.float64) -
                      torch.tensor(knockout[key]["raw_accumulator"], dtype=torch.float64)) / 48
        truth = torch.tensor(row["dot_product"], dtype=torch.float64)
        error = (prediction - truth).abs()
        result[key] = {"mean_absolute_error": float(error.mean()), "maximum_absolute_error": float(error.max()),
                       "fraction_inside_ideal_bound": float((error <= 3 * step ** 2 / 16).float().mean())}
    return result


def run_program(exp, native, programs, host):
    exp.model.load_state_dict(native)
    return {str(layer): bind_joint(exp, layer, bundle, host) for layer, bundle in sorted(programs.items())}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    args = parser.parse_args()
    archive = verify_archive()
    verify_data()
    plan_path = ROOT / "extension_forecast_v2.json"
    configuration = {"code_sha256": hash_file(Path(__file__)), "data_sha256": hash_file(Path("validation_data.py")),
                     "installer_sha256": hash_file(Path("fixed_capacity.py")),
                     "transport_amendment": "Canonical MNIST gzip replaces a truncated mirror copy; first attempt stopped before edits",
                     "canonical_mnist_train_sha256": CANONICAL_MNIST,
                     "digit_transfer": {"old_cover_per_digit": 4, "mnist_cover_per_digit": 4,
                                        "mnist_train_candidate_seed": 104707, "candidates_per_digit": 32,
                                        "prediction": "mixed bank improves fresh MNIST and USPS over the frozen joint bank, with fixed nominal slot count"},
                     "predicate": {"questions": ["Is the digit even?", "Is the digit odd?"],
                                   "encoding": "the user selects signed even/odd query bits; natural prompt prefix is a separate control",
                                   "prediction": "changing the query bit or negating the internal parity evidence changes stock greedy output"},
                     "dot_product": {"dimension": 3, "voxel_steps": list(DOT_STEPS),
                                     "hypothesis": "finer spline lowers classification error; outside ideal sign-margin band errors isolate numerical or host interference",
                                     "forecasts": [{"step": h, "hidden_slots": 12 * round(2 / h),
                                                    "last_slots": 2, "ideal_max_abs_error": 3 * h ** 2 / 16} for h in DOT_STEPS]}}
    if args.stage == "plan":
        if plan_path.exists():
            raise FileExistsError("Refusing to replace the extension forecast")
        write(plan_path, {"utc": datetime.now(timezone.utc).isoformat(), "cpu_ids": CPU_IDS,
                          "stage": "before any extension edits or held-out inference", "config": configuration})
        print("Frozen extension forecast", hash_file(plan_path), flush=True)
        return
    if read(plan_path)["config"] != configuration:
        raise ValueError("Extension configuration changed")

    exp = Experiment()
    native = {name: tensor.clone() for name, tensor in exp.model.state_dict().items()}
    basis, _ = carrier_basis(exp)
    scope, vision, amplitude, spec, bundles = training_bundle(exp, basis)
    host = sequence_batches(exp, training_replay())
    text = text_cohort()
    ground = sentence_losses(exp, text)
    holdout = digit_cohorts()
    exp.model.load_state_dict(type(exp.model).from_pretrained(archive, local_files_only=True, dtype=torch.float32).state_dict())
    reference = {name: vision.evaluate(x, y) for name, (x, y, _) in holdout.items()}
    train, truth = load_digits("optdigits.tra")
    old_ids = torch.tensor(read(Path("results/vision/pilot.json"))["gallery_indices"])
    old = covering_gallery(vision, train, truth, old_ids, 4)
    source, targets = mnist_training()
    candidates = sample(targets, 32, 104707)
    selected = covering_gallery(vision, reduced(source[candidates]), targets[candidates],
                                torch.arange(len(candidates)), 4)
    new = candidates[selected]
    gallery = torch.cat((train[old], reduced(source[new])))
    labels = torch.cat((truth[old], targets[new]))
    mixed = dict(zip((4, 5), vision.programs(gallery, labels, spec), strict=True))
    def dual_with_visual(programs):
        return {layer: [bundle[0]] + ([programs[layer] | {"also_protect": bundle[-1]["also_protect"]}]
                                     if layer in programs else [])
                for layer, bundle in bundles["joint"].items()}
    transfer_binding = run_program(exp, native, dual_with_visual(mixed), host)
    results = {"forecast": hash_file(plan_path), "mixed_bank": {"optdigits_train_ids": old.tolist(), "mnist_train_ids": new.tolist()},
               "transfer": {}, "transfer_binding": transfer_binding}
    for key, (images, expected, _) in holdout.items():
        actual = vision.evaluate(images, expected)
        chosen = (torch.tensor(actual["predictions"]) == expected).tolist()
        previous = (torch.tensor(reference[key]["predictions"]) == expected).tolist()
        results["transfer"][key] = {"correct": sum(chosen), "open_correct": actual["greedy_correct"], "frozen_correct": sum(previous),
                                    "n": len(chosen), "vs_frozen": paired_delta(chosen, previous),
                                    "predictions": actual["predictions"]}
    results["transfer_language_ppl"] = text_result(sentence_losses(exp, text), ground)
    results["transfer_scope"] = scope.evaluate(scope_cohort(), amplitude)["greedy_correct"]
    write(ROOT / "vision_extension.json", results)
    print("Transfer", {key: (row["frozen_correct"], row["correct"]) for key, row in results["transfer"].items()}, flush=True)

    dot = DotProduct(vision, scope, basis)
    vectors = dot.vectors()
    exp.model.load_state_dict(native)
    evidence = {"native": evaluate_dot(exp, dot, vectors, DOT_STEPS[0]), "arms": {}}
    for h in DOT_STEPS:
        programs = {layer: [program | {"also_protect": []}] for layer, program in dot.programs(h).items()}
        binding = run_program(exp, native, programs, host)
        score = evaluate_dot(exp, dot, vectors, h)
        before = exp.model.gpt_neox.layers[4].mlp.dense_4h_to_h
        slots = binding["4"]["programs"][0]["slots"]
        saved = before.weight[:, slots].clone()
        before.weight[:, slots] = 0
        without = evaluate_dot(exp, dot, vectors, h)
        before.weight[:, slots] = saved
        text_score = text_result(sentence_losses(exp, text), ground)
        evidence["arms"][str(h)] = {"scores": score, "knockout": without, "binding": binding, "text": text_score,
                                    "approximation": dot_approximation_report(score, without, h)}
        print("Dot", h, {k: (v["open"], v["n"]) for k, v in score.items()}, flush=True)
    write(ROOT / "dot_extension.json", evidence)

    experiment = ImagePredicate(exp, vision, scope, basis)
    programs = {layer: [program | {"also_protect": []}]
                for layer, program in experiment.programs(gallery, labels, spec).items()}
    binding = run_program(exp, native, programs, host)
    x, y, _ = holdout["mnist"]
    n = 200
    query = torch.cat([torch.ones(n), -torch.ones(n)])
    pixels = x[:n].repeat(2, 1)
    parity = y[:n].repeat(2).remainder(2) == 0
    correct = torch.tensor(scope.target_tokens)[(parity == (query > 0)).long()]
    packed = experiment.pack(pixels, query)
    predictions, _ = open_tokens(exp, packed)
    # Flip only the parity evidence in the layer-4 residual, keeping the image and typed query fixed.
    w = (experiment.votes @ torch.tensor([1, -1] * 5, dtype=torch.float64)).float()
    w /= w.norm()
    def flip_vote(_module, _inputs, output):
        state = output[0] if isinstance(output, tuple) else output
        modified = state - 2 * (state @ w)[..., None] * w
        return (modified, *output[1:]) if isinstance(output, tuple) else modified
    handle = exp.model.gpt_neox.layers[4].register_forward_hook(flip_vote)
    try:
        counter, _ = open_tokens(exp, packed)
    finally:
        handle.remove()
    no_image, _ = open_tokens(exp, experiment.pack(torch.zeros_like(pixels), query))
    shuffled = torch.randperm(n, generator=torch.Generator().manual_seed(8081))
    shuffled_image, _ = open_tokens(exp, experiment.pack(x[:n][shuffled].repeat(2, 1), query))
    native_text = text_result(sentence_losses(exp, text), ground)
    reverse_target = torch.tensor(scope.target_tokens)[(parity != (query > 0)).long()]
    # These natural prefixes conflict with the typed question. Check whether wording overrides the cue.
    prefixes = [("Is the digit odd? Reply True or False:", 1), ("Is the digit even? Reply True or False:", -1)]
    prompts = []
    for prompt, polarity in prefixes:
        tokens = exp.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        embedded = exp.model.gpt_neox.embed_in(tokens).expand(n, -1, -1)
        body = experiment.pack(x[:n], torch.full((n,), polarity))
        tokens, _ = open_tokens(exp, torch.cat((embedded, body), dim=1))
        prompts.append(tokens)
    contradicted = torch.cat(prompts)
    report = {"n": len(correct), "typed_correct": int((predictions == correct).sum()),
              "without_image_correct": int((no_image == correct).sum()),
              "shuffled_image_correct": int((shuffled_image == correct).sum()),
              "vote_reflection_correct_for_opposite": int((counter == reverse_target).sum()),
              "matching_predictions_that_flip": int(((predictions == correct) & (counter == reverse_target)).sum()),
              "opposite_query_flips": int(((predictions[:n] != predictions[n:]) &
                                           torch.isin(predictions[:n], torch.tensor(scope.target_tokens)) &
                                           torch.isin(predictions[n:], torch.tensor(scope.target_tokens))).sum()),
              "conflicting_prompt_follows_typed_query": int((contradicted == correct).sum()),
              "conflicting_prompt_follows_natural_text": int((contradicted == reverse_target).sum()),
              "binding": binding, "text": native_text}
    write(ROOT / "predicate_extension.json", report)
    print("Image predicate", report["typed_correct"], "/", report["n"], flush=True)
    verify_archive()


if __name__ == "__main__":
    main()
