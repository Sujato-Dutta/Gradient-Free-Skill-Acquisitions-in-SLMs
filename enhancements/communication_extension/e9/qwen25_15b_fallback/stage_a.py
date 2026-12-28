"""Frozen feasibility screen for the instruction-tuned Qwen host."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import time

from inference import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cpu_frozen_followup import require_cpu, write
from cpu_placement import prepare, source_programs
from cpu_repair import gram, local_scores, muted_digit, solve
from cpu_vote_permutation import read_local
from multimodal_hosts import StudyHost
from multimodal_retention import document_ratio
from multimodal_study import GARMENTS, trace
from replication_core import Block, sentence_batches, text_nll
from replication_inventory import digest
from replication_study import active_apply, fit_bindings, pair_text
from visual_pilot import load_digits


DIRECT = "Read the handwritten digit in the raster. Reply with just one digit."
INDIRECT = "What numeral should a clerk enter from the pictured mark? Give only the digit."
DEV = "Which number from zero to nine is written in the image? Output one digit."
CALIBRATE = "Identify the digit shown above. Give a single numeral."
QA = (
    ("Which tool measures time?", ("ruler", "clock", "scale", "thermometer"), "B"),
    ("Which planet is closest to the Sun?", ("Venus", "Earth", "Mars", "Mercury"), "D"),
    ("What is 7 plus 8?", ("15", "14", "16", "17"), "A"),
    ("Which animal is a mammal?", ("trout", "eagle", "whale", "frog"), "C"),
    ("Water freezes at what temperature on the Celsius scale?", ("zero", "ten", "fifty", "one hundred"), "A"),
    ("How many centimeters are in a meter?", ("ten", "fifty", "one hundred", "one thousand"), "C"),
    ("Which object is used to unlock a door?", ("cup", "brush", "plate", "key"), "D"),
    ("What remains when you subtract 9 from 13?", ("three", "four", "five", "six"), "B"),
    ("Which season follows winter?", ("autumn", "summer", "spring", "winter"), "C"),
    ("Which shape has exactly three sides?", ("triangle", "square", "circle", "hexagon"), "A"),
    ("Which food comes from a tree?", ("rice", "apple", "lettuce", "potato"), "B"),
    ("Which number is divisible by both 2 and 3?", ("five", "eight", "nine", "twelve"), "D"),
    ("Leo took an umbrella because it was raining. What did Leo take?", ("hat", "coat", "bag", "umbrella"), "D"),
    ("Which material is usually transparent?", ("brick", "glass", "paper", "wood"), "B"),
    ("A box has two red balls and three blue balls. How many balls are in it?", ("three", "four", "five", "six"), "C"),
    ("Which direction is opposite to east?", ("west", "north", "south", "up"), "A"),
    ("Mia put the letter under a book. Where is the letter?", ("under the book", "in the drawer", "above the book", "in the bag"), "A"),
    ("What do bees commonly collect from flowers to make honey?", ("soil", "seeds", "sand", "nectar"), "D"),
    ("Which thing is normally found in a kitchen?", ("traffic light", "oven", "lighthouse", "mailbox"), "B"),
    ("The bus leaves at noon. When does it leave?", ("sunrise", "midnight", "noon", "sunset"), "C"),
    ("What is half of eighteen?", ("seven", "eight", "nine", "ten"), "C"),
    ("Which of these is a musical instrument?", ("hammer", "spoon", "shovel", "violin"), "D"),
    ("One carton has six eggs. How many eggs are in two full cartons?", ("twelve", "eight", "ten", "fourteen"), "A"),
    ("Ana arrived before Max. Who arrived first?", ("Max", "Ana", "both together", "neither"), "B"),
)


class QwenHost(StudyHost):
    """Use the existing SwiGLU installer with the Qwen2 decoder and tied head."""

    def __init__(self, path, protocol, receipt):
        self.name = protocol["repo"].rsplit("/", 1)[-1].lower()
        options = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(path, **options)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float32, attn_implementation="eager", **options
        ).eval().requires_grad_(False)
        self.input = self.model.get_input_embeddings()
        self.head = self.model.get_output_embeddings()
        self.base = self.model.base_model
        self.final_norm = self.base.norm
        self.width = self.model.config.hidden_size
        self.gated = True
        self.blocks = {
            i: Block(layer.mlp, layer.post_attention_layernorm, layer.mlp.gate_proj,
                     layer.mlp.down_proj, multiplier=layer.mlp.up_proj)
            for i, layer in enumerate(self.base.layers[-3:], 3)
        }
        self.layer_indices = {i: len(self.base.layers) - 6 + i for i in self.blocks}
        self.identity = {"repo": protocol["repo"], "revision": receipt["revision"],
                         "sha256": receipt["sha256"]["model.safetensors"],
                         "parameters": protocol["expected_parameters"]}
        if self.model.config.model_type != "qwen2" or self.input.weight is not self.head.weight:
            raise ValueError("Expected the pinned Qwen2 architecture and tied head")
        self.head_backup = {name: tensor.clone() for name, tensor in self.head.state_dict().items()}
        self.verify_head()

    @property
    def bos(self):
        return self.model.config.bos_token_id


def text_suffix(host, prompt):
    ids = host.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True
    )
    return host.input(torch.tensor(ids))[None]


def multimodal_inputs(host, prompt, delay, raster=None):
    text = text_suffix(host, prompt)
    marker = host.input(torch.tensor(host.tokenizer.encode(" .", add_special_tokens=False)))[None]
    if marker.shape[1] != 1:
        raise ValueError("The registered delay marker must be one Qwen token")
    text = torch.cat((marker.expand(1, delay, -1), text), dim=1)
    if raster is None:
        return text
    return torch.cat((raster, text.expand(len(raster), -1, -1)), dim=1)


def top_ids(host, prepared):
    return torch.cat([host.head(host.forward(inputs_embeds=row)[:, -1]).argmax(1)
                      for row in prepared.split(12)])


def qa_test(host):
    if len(QA) != 24:
        raise ValueError("Expected the fixed QA panel")
    result = []
    for question, options, expected in QA:
        choices = "\n".join(f"{letter}. {option}" for letter, option in zip("ABCD", options, strict=True))
        message = f"{question}\n{choices}\nReply with exactly the letter of the correct option."
        token_id = int(top_ids(host, text_suffix(host, message))[0])
        observed = host.tokenizer.decode([token_id]).strip().upper()
        result.append({"question": question, "expected": expected, "prediction": observed,
                       "token_id": token_id, "correct": observed == expected})
    return {"accuracy": sum(r["correct"] for r in result) / len(result), "items": result}


def sample(labels, per_class, generator, eligible=None):
    if eligible is None:
        eligible = torch.ones(len(labels), dtype=torch.bool)
    trials = []
    for label in range(10):
        candidates = torch.where((labels == label) & eligible)[0]
        if len(candidates) < per_class:
            raise ValueError("Insufficient eligible examples for the locked split")
        trials.append(candidates[torch.randperm(len(candidates), generator=generator)[:per_class]])
    return torch.cat(trials)


def text_retention(host, panel):
    docs = {name: {k: v[:8] for k, v in list(panel[name].items())[:8]} for name in ("gum", "wiki")}
    corpus = {name: [s for v in groups.values() for s in v] for name, groups in docs.items()}
    corpus.update(ewt=panel["ewt"][:64], story=panel["domain"]["tinystories"][:64])
    batches = {k: sentence_batches(host, items, batch=8) for k, items in corpus.items()}
    before = {k: text_nll(host, rows) for k, rows in batches.items()}

    def compare():
        result = {}
        for name, inputs in batches.items():
            native, counts = before[name]
            edited, current_counts = text_nll(host, inputs)
            if not torch.equal(current_counts, counts):
                raise ValueError("Retention tokens are unpaired")
            paired = (document_ratio(native, edited, counts, docs[name]) if name in docs
                      else pair_text(edited, native, counts))
            paired.pop("nll_sum_by_sentence", None)
            result[name] = paired | {
                "native_ppl": float((native.sum() / counts.sum()).exp()),
                "edited_ppl": float((edited.sum() / counts.sum()).exp()),
                "tokens": int(counts.sum()),
            }
        return result

    return compare


def paired_gap(current, comparison, labels, seed):
    values = (current.double() - comparison.double()).reshape(-1, len(labels)).mean(0)
    rng = torch.Generator().manual_seed(seed)
    samples = []
    for label in range(10):
        subset = values[labels == label]
        indices = torch.randint(len(subset), (3000, len(subset)), generator=rng)
        samples.append(subset[indices].mean(1))
    draw = torch.stack(samples).mean(0)
    bounds = torch.quantile(draw, torch.tensor([.025, .975], dtype=draw.dtype))
    return {"estimate": float(values.mean()), "ci95": bounds.tolist()}


def detect_value_targets(host, layer, raster, slots, delays, panel):
    """Project the causal prototype write into one shared value group."""
    attention = layer.self_attn
    observations = {"residual": [], "input": [], "attention": [], "protected": []}

    def capture_values(_module, args):
        value = args[0].detach()
        observations["input"].append(value[:, 0].double())
        observations["protected"].append(value[:, 1:].reshape(-1, host.width).double())

    def capture_write(_module, args):
        observations["residual"].append(args[0][:, 0].double())

    def capture_mass(_module, _args, output):
        observations["attention"].append(output[1][:, :, -1, 0].double())

    handles = [attention.v_proj.register_forward_pre_hook(capture_values),
               layer.register_forward_pre_hook(capture_write),
               attention.register_forward_hook(capture_mass)]
    try:
        for delay in delays:
            for group in raster.split(12):
                host.forward(inputs_embeds=multimodal_inputs(host, CALIBRATE, delay, group))
        active = {key: torch.cat(value) for key, value in observations.items()}
        for values in observations.values():
            values.clear()
        with muted_digit(host.blocks[4], slots):
            for group in raster.split(12):
                host.forward(inputs_embeds=multimodal_inputs(host, CALIBRATE, delays[0], group))
        difference = active["residual"][:len(raster)] - torch.cat(observations["residual"])
        for values in observations.values():
            values.clear()
        for text in panel["calibration"][:24]:
            ids = host.tokenizer.encode(text, add_special_tokens=False)
            host.forward(input_ids=torch.tensor([ids]))
        protected = torch.cat([active["protected"], *observations["input"], *observations["protected"]])
    finally:
        for handle in handles:
            handle.remove()
    head_dim = attention.head_dim
    n_groups = attention.v_proj.out_features // head_dim
    n_heads = attention.q_proj.out_features // head_dim
    if n_heads != n_groups * attention.num_key_value_groups:
        raise ValueError("Inconsistent Qwen grouped-query shapes")
    group_width = attention.num_key_value_groups
    mass = active["attention"].mean(0).reshape(n_groups, group_width)
    maps = attention.o_proj.weight.double().T.reshape(n_groups, group_width, head_dim, host.width)
    group_index = int(mass.sum(1).argmax())
    mixing = mass[group_index] / mass[group_index].sum().clamp_min(1e-12)
    projection = (mixing[:, None, None] * maps[group_index]).sum(0)
    projected_target = difference @ torch.linalg.pinv(projection)
    span = slice(group_index * head_dim, (group_index + 1) * head_dim)
    details = {"value_group": group_index, "query_heads_affected": list(range(
        group_index * group_width, (group_index + 1) * group_width)),
        "mean_image_attention_by_head": active["attention"].mean(0).tolist(),
        "projection_relative_error": float((projected_target @ projection - difference).norm() /
                                           difference.norm().clamp_min(1e-12))}
    return span, active["input"][:len(raster)], protected, projected_target, details


@contextmanager
def value_edit(attention, span, delta):
    weights = attention.v_proj.weight[span]
    old = weights.clone()
    try:
        weights.add_(delta.T.to(weights))
        yield
    finally:
        weights.copy_(old)


def retrieval(host, pixels, y, digits, prompts, delays):
    results = {}
    for prompt in prompts:
        for delay in delays:
            output = top_ids(host, multimodal_inputs(host, prompt, delay, pixels))
            if pixels is None:
                output = output.expand(len(y))
            results[f"{prompt}/{delay}"] = output.tolist()
    correct = torch.tensor(list(results.values())) == digits[y]
    return correct, {"acc": float(correct.double().mean()), "token_ids": results}


@torch.inference_mode()
def run(spec_path, checkpoint, panel_path, output):
    require_cpu()
    start = time.perf_counter()
    protocol = json.loads(spec_path.read_bytes())
    cfg, gate = protocol["stage_a"], protocol["stage_a"]["limits"]
    receipt = json.loads(checkpoint.read_bytes())
    snapshot = Path(receipt["snapshot"])
    for name, checksum in receipt["sha256"].items():
        if digest(snapshot / name) != checksum:
            raise ValueError(f"Checkpoint source hash changed for {name}")
    if (receipt["revision"], receipt["sha256"]["model.safetensors"]) != (
        protocol["revision"], protocol["weights_sha256"]
    ):
        raise ValueError("Checkpoint is outside the registered protocol")
    if cfg["qa_cases"] != len(QA):
        raise ValueError("QA case count differs from the protocol")
    host = QwenHost(snapshot, protocol, receipt)
    native_qa = qa_test(host)
    print("E9 native QA", native_qa["accuracy"], flush=True)
    report = {"stage": "A", "protocol_sha256": digest(spec_path), "model": host.identity,
              "native_qa": native_qa, "checks": {"native_qa": native_qa["accuracy"] >= gate["native_qa_accuracy"]}}
    if not report["checks"]["native_qa"]:
        report["passed"] = False
        write(output, report)
        return

    panel = torch.load(panel_path, weights_only=True, map_location="cpu")
    rng = torch.Generator().manual_seed(protocol["seed"])
    train, labels = load_digits("optdigits.tra")
    test, test_y = load_digits("optdigits.tes")
    eligible = torch.ones(len(labels), dtype=torch.bool)
    bank = sample(labels, 4, rng, eligible)
    eligible[bank] = False
    fit_ids = sample(labels, cfg["construction_images_per_digit"], rng, eligible)
    eligible[fit_ids] = False
    dev_ids = sample(labels, cfg["development_images_per_digit"], rng, eligible)
    test_ids = sample(test_y, cfg["heldout_images_per_digit"], rng)
    report["inputs"] = {"prototype": bank.tolist(), "fit": fit_ids.tolist(), "dev": dev_ids.tolist(),
                        "heldout": test_ids.tolist(), "panel_sha256": digest(panel_path),
                        "train_sha256": digest(Path("assets/vision/optdigits.tra")),
                        "test_sha256": digest(Path("assets/vision/optdigits.tes"))}
    vocab = {"digit": [host.single((str(i),)) for i in range(10)],
             "apparel": [host.single(forms) for forms in GARMENTS.values()],
             "dot": [host.single((" False", " false", "False", "false")),
                     host.single((" True", " true", "True", "true"))]}
    digits = torch.tensor(vocab["digit"])
    source = source_programs()
    native_trace = trace(host, sentence_batches(host, panel["calibration"][:48], batch=8))
    compare = text_retention(host, panel)
    port, image, axis, recovery, grouping, programs, guards = prepare(
        host, source, native_trace, vocab, panel, (3, 4)
    )
    gallery_labels = labels[bank]
    _, digit = source.vision.programs(train[bank], gallery_labels, source.spec)
    digit["writes"] = axis[:, gallery_labels].T * source.spec["gain"]
    fits, bindings, gates, fit_elapsed = fit_bindings(
        host, port, programs | {"digit": {4: digit}}, grouping, native_trace, guards, recovery
    )
    slots = fits[4][0][:len(bank)]
    active_apply(recovery, fits, bindings)
    marker = source.vision.mode
    heldout_pixels, heldout_labels = test[test_ids], test_y[test_ids]
    heldout = image(heldout_pixels, marker)
    local_before = local_scores(host, lambda x, m: port.pack(x) if m is None else image(x, m),
                               marker, source.basis[:, 8], source, panel, heldout_pixels, heldout_labels, vocab)
    _, votes = read_local(host, heldout, host.blocks[4], slots,
                          torch.nn.functional.one_hot(gallery_labels, num_classes=10).float())
    placement_retention = compare()
    placement_qa = qa_test(host)
    report["placement"] = {"local": local_before, "retention": placement_retention, "qa": placement_qa,
                           "prototype_accuracy": float((votes == heldout_labels).double().mean()),
                           "slots": {i: fits[i][0].tolist() for i in fits}, "layer_indices": host.layer_indices,
                           "compile_seconds": fit_elapsed, "gates": gates, "vocab": vocab}
    local_acc = local_before["digit"]["greedy"]["correct"] / len(heldout_labels)
    report["checks"].update(
        local_digit=local_acc >= gate["local_digit_accuracy"],
        placement_perplexity=max(row["ci95"][1] for row in placement_retention.values()) <= gate["perplexity_ratio_upper_bound"],
        placement_qa=native_qa["accuracy"] - placement_qa["accuracy"] <= gate["max_qa_accuracy_loss"],
    )
    print("E9 placement", local_acc, report["placement"]["prototype_accuracy"], report["checks"], flush=True)
    layer = host.base.layers[-1]
    fit_emb = image(train[fit_ids], marker)
    dev_emb = image(train[dev_ids], marker)
    span, x, protection, target, diagnostics = detect_value_targets(host, layer, fit_emb, slots, cfg["delays"], panel)
    delta = solve(gram(x) + cfg["protection_weight"] * gram(protection),
                  x.T @ target / len(x), cfg["ridge"])
    arms = {}
    for gain in cfg["gain_grid"]:
        with value_edit(layer.self_attn, span, delta * gain):
            _, record = retrieval(host, dev_emb, labels[dev_ids], digits, (DEV,), cfg["delays"])
        arms[gain] = record["acc"]
        print("E9 development gain", gain, record["acc"], flush=True)
    gain = max(arms, key=lambda value: (arms[value], -value))
    prompts, delays = (DIRECT, INDIRECT), cfg["delays"]
    placement_correct, placement = retrieval(host, heldout, heldout_labels, digits, prompts, delays)
    with value_edit(layer.self_attn, span, delta * gain):
        current, active = retrieval(host, heldout, heldout_labels, digits, prompts, delays)
        # The scored image order is grouped by class. This cyclic shift preserves count
        # and presents a different digit class on every row.
        shuffled, shuffle = retrieval(host, heldout.roll(cfg["heldout_images_per_digit"], dims=0),
                                      heldout_labels, digits, prompts, delays)
        no_image, text = retrieval(host, None, heldout_labels, digits, prompts, delays)
        with muted_digit(host.blocks[4], slots):
            muted, mute = retrieval(host, heldout, heldout_labels, digits, prompts, delays)
        local_after = local_scores(host, lambda z, m: port.pack(z) if m is None else image(z, m),
                                  marker, source.basis[:, 8], source, panel, heldout_pixels, heldout_labels, vocab)
        retained = compare()
        qa = qa_test(host)
        host.verify_head()
    gaps = {name: paired_gap(current, values, heldout_labels, protocol["seed"]) for name, values in (
        ("placement", placement_correct), ("class_shuffled", shuffled), ("text_only", no_image), ("muted", muted)
    )}
    local_losses = {k: (local_before[k]["greedy"]["correct"] - local_after[k]["greedy"]["correct"]) /
                    local_before[k]["greedy"]["n"] for k in local_before}
    report["communication"] = {"gain": gain, "development": arms, "diagnostics": diagnostics,
                               "active": active, "placement": placement, "class_shuffled": shuffle,
                               "text_only": text, "muted": mute, "gaps": gaps, "local": local_after,
                               "local_loss": local_losses, "retention": retained, "qa": qa}
    report["checks"].update(
        delayed_accuracy=active["acc"] >= gate["delayed_digit_accuracy"],
        advantage_over_controls=min(row["ci95"][0] for row in gaps.values()) >= gate["advantage_over_every_control_lower_bound"],
        perplexity=max(row["ci95"][1] for row in retained.values()) <= gate["perplexity_ratio_upper_bound"],
        qa=native_qa["accuracy"] - qa["accuracy"] <= gate["max_qa_accuracy_loss"],
        auxiliary=max(local_losses.values()) <= gate["max_auxiliary_accuracy_loss"],
    )
    report["elapsed_seconds"] = time.perf_counter() - start
    report["passed"] = all(report["checks"].values())
    if report["passed"]:
        overlay = output.with_suffix(".pt")
        with overlay.open("xb") as stream:
            torch.save({
                "checkpoint": host.identity, "layers": host.layer_indices,
                "mlp": {i: host.blocks[i].mlp.state_dict() for i in fits},
                "value_span": (span.start, span.stop), "value_delta": (gain * delta).T.float(),
                "port": {"map": port.map, "scale": port.scale, "homogeneous": port.homogeneous,
                         "homogeneous_scale": port.homogeneous_scale},
                "prototypes": bank, "slots": slots, "vocab": vocab,
            }, stream)
        report["overlay_sha256"] = digest(overlay)
    write(output, report)
    print("E9 Stage A", report["checks"], "passed", report["passed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "checkpoint", "panel", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.protocol, args.checkpoint, args.panel, args.output)
