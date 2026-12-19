"""Evaluate compensated gated slot reuse and constrained host reconstruction."""

import argparse
import json
import math
import time
from pathlib import Path

from inference import CPU_IDS, AutoModelForCausalLM, Experiment, torch

from autonomous_vision import Autonomous
from fetch_assets import MODEL_REVISION
from interference_data import scope_splits, text_splits
from pilot import write
from preservation import image_batches, repair, sentence_losses, sequence_batches, text_result, trace
from scope_circuit import carrier_basis
from scope_pilot import Scorer, hash_file, summarize
from visual_pilot import Visual, load_digits, sample


ROOT = Path("results/interference")
PPL_LIMIT = 1.05
TASK_TARGET = 0.95


def snapshot(exp):
    return {name: tensor.clone() for name, tensor in exp.model.state_dict().items()}


def scope_score(scorer, rows):
    odds, top, _ = scorer.score(rows)
    return summarize(rows, odds, top)


def separation_spectrum(activations):
    singular = torch.linalg.svdvals(activations)
    return {"width": activations.shape[1], "rank_at_relative_1e-6": int((singular > singular[0] * 1e-6).sum()),
            "second_moment_top_90_percent_rank": int(torch.searchsorted(singular.square().cumsum(0),
                                                                           0.9 * singular.square().sum())) + 1}


def choose(rows, field, reference_correct):
    valid = [row for row in rows if row[field] >= TASK_TARGET * reference_correct and row["text_ratio"] <= PPL_LIMIT]
    if valid:
        return max(valid, key=lambda row: (row[field], row.get("greedy", 0), -row["text_ratio"]))
    return min(rows, key=lambda row: (max(0, TASK_TARGET - row[field] / max(reference_correct, 1)) +
                                      max(0, math.log(row["text_ratio"] / PPL_LIMIT)),
                                      -row.get("greedy", 0)))


@torch.inference_mode()
def save_model(exp, relative):
    path = ROOT / "checkpoints" / relative
    if not path.exists():
        exp.model.save_pretrained(path)
        exp.tokenizer.save_pretrained(path)
    return str(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("vision", "scope", "joint"))
    parser.add_argument("--two-sided-scope", action="store_true", help="Start the joint run from the two-sided scope repair")
    parser.add_argument("--joint-replay", action="store_true", help="Protect scoped activations during joint neuron reuse")
    args = parser.parse_args()
    started = time.perf_counter()
    exp = Experiment()
    model = exp.model
    scorer = Scorer(exp)
    basis, _ = carrier_basis(exp)
    weights = snapshot(exp)
    auto = Autonomous(exp, basis)
    txt, scopes = text_splits(), scope_splits()
    vision_prior = json.loads(Path("results/vision/pilot.json").read_text(encoding="utf-8"))
    scope_prior = json.loads(Path("results/scope/compact.json").read_text(encoding="utf-8"))
    agreement_path = Path("results/checkpoints/rotary_gate/model.safetensors")
    scope_path = Path("results/scope/compact_checkpoint/model.safetensors")
    hashes = {str(path): hash_file(path) for path in (agreement_path, scope_path, Path("results/vision/pilot.json"))}
    train, y_train = load_digits("optdigits.tra")
    test, y_test = load_digits("optdigits.tes")
    reference = torch.tensor(vision_prior["gallery_indices"])
    previous_test = torch.tensor(vision_prior["official_test_indices"])
    fresh = sample(y_test, 40, 97012, previous_test)
    vdev = sample(y_train, 5, 252, reference)
    assert not torch.isin(fresh, previous_test).any()
    gallery, gallery_labels = train[reference], y_train[reference]
    image_fresh, image_truth = test[fresh], y_test[fresh]
    host = sequence_batches(exp, txt["carrier"])
    scope_cal = sequence_batches(exp, [row.text() for row in scopes["carrier"]])
    # A scope prompt has a literal leading-space witness. The tokenizer receives it unchanged.
    vision_cal = image_batches(auto.pack(train[vdev]))
    dev_text = txt["development"][:48]
    native_dev = sentence_losses(exp, dev_text)
    native_fresh = sentence_losses(exp, txt["test"])
    report = {"model_revision": MODEL_REVISION, "cpu_ids": CPU_IDS,
              "parameters": sum(weight.numel() for weight in model.parameters()),
              "targets": {"max_ppl_ratio": PPL_LIMIT, "min_relative_installed_accuracy": TASK_TARGET},
              "prior_hashes": hashes, "fresh_text_indices": txt["test_indices"], "fresh_vision_indices": fresh.tolist(),
              "base": {"text": text_result(native_fresh)}}
    if args.stage == "vision":
        auto.lexical = auto.lexical_directions()
        old_vision = Visual(exp, basis)
        prior_choice = vision_prior["selected"]
        report["base"]["autonomous_vision"] = auto.evaluate(image_fresh, image_truth)
        old_vision.install(prior_choice["temperature"], prior_choice["gain"], preserve_native_values=prior_choice["native_values"])
        previous = {"fresh": old_vision.score(image_fresh, image_truth, gallery, gallery_labels),
                    "dev": old_vision.score(train[vdev], y_train[vdev], gallery, gallery_labels)}
        report["gallery_baseline"] = previous
        model.load_state_dict(weights)
        calibration_cache = {}
        for layer in (4, 5):
            features, _, normalized = trace(exp, host, layer, read=True)
            calibration_cache[layer] = (features, normalized)
        report["native_activation_spectra"] = {str(layer): separation_spectrum(values[0]) for layer, values in calibration_cache.items()}
        dev_rows = []
        for layer, threshold, gain, dictionary in ((5, 2.5, 80, "dual"), (5, 4.0, 80, "dual"),
                                                    (5, 5.3, 130, "dual"), (5, 6.0, 300, "dual"),
                                                    (5, 4.0, 180, "lexical"), (5, 5.3, 350, "lexical"),
                                                    (5, 6.0, 550, "lexical"), (4, 4.0, 210, "dual")):
            model.load_state_dict(weights)
            spec = {"layer": layer, "threshold": threshold, "gain": gain, "dictionary": dictionary,
                    "allocation": "conditional", "compensate": True}
            geometry = auto.install(gallery, gallery_labels, host, spec, precomputed=calibration_cache[layer])
            output = auto.evaluate(train[vdev], y_train[vdev])
            val = text_result(sentence_losses(exp, dev_text), native_dev)
            dev_rows.append({"spec": spec, "text_ratio": val["ppl_ratio"], "correct": output["correct"],
                             "greedy": output["greedy_correct"], "geometry": geometry})
            print("vision screen", layer, threshold, dictionary, output["correct"], output["greedy_correct"],
                  round(val["ppl_ratio"], 4), flush=True)
        selected = choose(dev_rows, "correct", previous["dev"]["correct"])
        report["development"] = dev_rows
        report["selected"] = selected
        report["arms"] = {}
        for name, overrides in (("selected", {}), ("no_compensation", {"compensate": False}),
                                ("energy_allocation", {"allocation": "energy"}), ("no_gate", {"gate": False})):
            model.load_state_dict(weights)
            spec = selected["spec"] | overrides
            geometry = auto.install(gallery, gallery_labels, host, spec, precomputed=calibration_cache[spec["layer"]])
            arm = {"geometry": geometry, "vision": auto.evaluate(image_fresh, image_truth),
                   "text": text_result(sentence_losses(exp, txt["test"]), native_fresh)}
            if name == "selected":
                arm["checkpoint"] = save_model(exp, "autonomous_vision")
                arm["with_text_prompt"] = auto.evaluate(image_fresh[:100], image_truth[:100], "The digit in the attached image is")
                shuffled = torch.randperm(64, generator=torch.Generator().manual_seed(887))
                arm["scrambled_query"] = auto.evaluate(image_fresh[:100, shuffled], image_truth[:100])
                decoded = {token: digit for digit, token in enumerate(auto.digit_ids)}
                direct = [decoded.get(token, "unknown") for token in arm["vision"]["open_tokens"][:100]]
                unseen = image_truth[:100]
                arm["parity_after_generated_digit"] = auto.reasoning(direct, unseen, images=image_fresh[:100])
                arm["parity_text_oracle"] = auto.reasoning(unseen.tolist(), unseen)
                arm["parity_image_only_question"] = auto.reasoning([None] * 100, unseen, images=image_fresh[:100])
            report["arms"][name] = arm
            print("vision", name, arm["vision"]["correct"], arm["vision"]["greedy_correct"], arm["text"]["ppl_ratio"], flush=True)
            write(ROOT / "vision.json", report)
    elif args.stage == "scope":
        report["base"]["scope"] = scope_score(scorer, scopes["test"])
        teacher = {layer: trace(exp, host, layer)[1] for layer in range(6)}
        scope_model = AutoModelForCausalLM.from_pretrained(scope_path.parent, local_files_only=True, dtype=torch.float32,
                                                          attn_implementation="eager").eval()
        model.load_state_dict(scope_model.state_dict())
        installed = snapshot(exp)
        report["prior_scope"] = {"scope": scope_score(scorer, scopes["test"]),
                                 "text": text_result(sentence_losses(exp, txt["test"]), native_fresh)}
        scope_dev = scope_score(scorer, scopes["development"])["open_vocab_correct"]
        prior_slots = scope_prior["variants"]["unguarded"]["parameters"]
        excluded = {int(name.split("_")[1]): ids for name, ids in prior_slots.items() if name.startswith("mlp_")}
        trials = []
        for mode, penalty, fraction in (("exact", 1, 0.25), ("spectral", 4, 0.30), ("spectral", 15, 0.60),
                                        ("soft", 4, 1.0), ("soft", 40, 1.0), ("soft", 350, 1.0)):
            model.load_state_dict(installed)
            geometry = repair(exp, range(6), teacher, host, scope_cal, mode, penalty, fraction, excluded)
            output = scope_score(scorer, scopes["development"])
            val = text_result(sentence_losses(exp, dev_text), native_dev)
            trials.append({"mode": mode, "penalty": penalty, "fraction": fraction, "greedy": output["open_vocab_correct"],
                           "correct": output["correct"], "text_ratio": val["ppl_ratio"], "geometry": geometry})
            print("scope screen", mode, penalty, output["open_vocab_correct"], round(val["ppl_ratio"], 4), flush=True)
        selected = choose(trials, "greedy", scope_dev)
        report["development"] = trials
        report["selected"] = selected
        model.load_state_dict(installed)
        repair(exp, range(6), teacher, host, scope_cal, selected["mode"], selected["penalty"], selected["fraction"], excluded)
        report["repaired"] = {"scope": scope_score(scorer, scopes["test"]),
                             "text": text_result(sentence_losses(exp, txt["test"]), native_fresh),
                             "checkpoint": save_model(exp, "scoped_negation_repaired")}
        print("scope", report["repaired"]["scope"]["open_vocab_correct"], report["repaired"]["text"]["ppl_ratio"], flush=True)
    else:
        visual = json.loads((ROOT / "vision.json").read_text(encoding="utf-8"))
        scope = json.loads((ROOT / "scope.json").read_text(encoding="utf-8"))
        auto.lexical = auto.lexical_directions()
        teacher = {layer: trace(exp, host, layer)[1] for layer in (4, 5)}
        starting_scope = "results/scope/compact_checkpoint"
        if scope["selected"]["greedy"] >= TASK_TARGET * len(scopes["development"]) and scope["selected"]["text_ratio"] < 2:
            starting_scope = scope["repaired"]["checkpoint"]
        frontier_path = ROOT / "scope_frontier.json"
        if frontier_path.exists():
            frontier = json.loads(frontier_path.read_text(encoding="utf-8"))
            if frontier["trust_selected"]["greedy"] >= TASK_TARGET * len(scopes["development"]):
                starting_scope = frontier["checkpoint"]
        if args.two_sided_scope:
            safe = json.loads((ROOT / "scope_safe.json").read_text(encoding="utf-8"))
            starting_scope = safe["checkpoint"]
        scope_model = AutoModelForCausalLM.from_pretrained(starting_scope, local_files_only=True,
                                                          dtype=torch.float32, attn_implementation="eager").eval()
        model.load_state_dict(scope_model.state_dict())
        report["starting_scope_checkpoint"] = starting_scope
        prior_slots = scope_prior["variants"]["unguarded"]["parameters"]
        spec = visual["selected"]["spec"]
        excluded = prior_slots.get(f"mlp_{spec['layer']}", [])
        old, _, normalized = trace(exp, host + scope_cal, spec["layer"], read=True)
        norm = model.gpt_neox.layers[spec["layer"]].post_attention_layernorm
        restored = (normalized - norm.bias.double()) / norm.weight.double()
        # Allocate the image marker in the complement of the scope circuit's live registers.
        from scope_compact import Compact

        available = [i for i in range(basis.shape[1]) if i not in Compact.live]
        modes = basis[:, available]
        both = torch.cat((modes, -modes), dim=1)
        maxima = (restored @ both).max(dim=0).values
        mode_index = int(maxima.argmin())
        auto.mode = both[:, mode_index]
        vision_cal = image_batches(auto.pack(train[vdev]))
        report["image_marker_selection"] = {"available_axes": available, "selected_index": mode_index,
                                             "host_plus_scope_maximum": float(maxima[mode_index])}
        if args.two_sided_scope and not args.joint_replay:
            text_features, _, text_normalized = trace(exp, host, spec["layer"], read=True)
            inputs = (text_features, text_normalized)
        else:
            inputs = (old, normalized)
        geometry = auto.install(gallery, gallery_labels, host, spec, protected_slots=excluded, precomputed=inputs,
                                gate_inputs=normalized)
        report["allocation"] = geometry
        report["joint_replay"] = args.joint_replay
        joint = snapshot(exp)
        tests = {}
        for name in ("joint", "joint_postcompensated"):
            model.load_state_dict(joint)
            correction = None
            if name == "joint_postcompensated":
                combined = scope_cal + vision_cal
                guard = {5: prior_slots["mlp_5"], spec["layer"]: excluded + geometry["slots"]}
                from scope_circuit import END, RESULT

                protected = {4: basis[:, [END, RESULT]]} if args.two_sided_scope else None
                correction = repair(exp, (4, 5), teacher, host, combined, "soft", 40, 1.0, guard,
                                    step=0.1, angular=True, protected_writes=protected)
            tests[name] = {"text": text_result(sentence_losses(exp, txt["test"]), native_fresh),
                           "scope": scope_score(scorer, scopes["test"]),
                           "vision": auto.evaluate(image_fresh, image_truth), "repair": correction,
                           "checkpoint": save_model(exp, f"replay_{name}" if args.joint_replay else
                                                    f"two_sided_{name}" if args.two_sided_scope else name)}
            x = tests[name]
            print(name, x["scope"]["open_vocab_correct"], x["vision"]["correct"], x["text"]["ppl_ratio"], flush=True)
        report["variants"] = tests
    assert torch.equal(weights["embed_out.weight"], model.embed_out.weight)
    assert {path: hash_file(path) for path in hashes} == hashes
    report["preserved_original_checkpoints"] = True
    report["seconds"] = round(time.perf_counter() - started, 2)
    file = "joint_replay" if args.joint_replay else "joint_safe" if args.stage == "joint" and args.two_sided_scope else args.stage
    write(ROOT / f"{file}.json", report)


if __name__ == "__main__":
    main()
