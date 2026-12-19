"""Two-core evaluation of joint recoverability, packed scope, and visual features."""

import argparse
import gzip
import json
import math
import struct
from pathlib import Path

from inference import CPU_IDS, AutoModelForCausalLM, Experiment, torch

from capacity_data import fresh_scope, fresh_text, fresh_vision_indices
from fetch_assets import ASSETS
from geometric_vision import GeometricVision, shift
from interference_data import scope_splits, text_splits
from interference_pilot import scope_score, snapshot
from packed_scope import PackedScope
from pilot import write
from preservation import sentence_losses, sequence_batches, text_result
from scope_circuit import carrier_basis
from scope_pilot import Scorer, hash_file
from visual_pilot import load_digits, sample


ROOT = Path("results/fixed_capacity")


def stats_ratio(selected, reference, truth):
    a = (torch.tensor(selected) == truth).float()
    b = (torch.tensor(reference) == truth).float()
    rng = torch.Generator().manual_seed(45083)
    draws = torch.randint(len(truth), (4000, len(truth)), generator=rng)
    ratios = a[draws].sum(dim=1) / b[draws].sum(dim=1).clamp_min(1)
    delta = (a[draws] - b[draws]).mean(dim=1)
    return {"ratio": float(a.sum() / b.sum().clamp_min(1)), "ratio_ci95": torch.quantile(ratios, torch.tensor([0.025, 0.975])).tolist(),
            "accuracy_delta": float((a - b).mean()), "paired_delta_ci95": torch.quantile(delta, torch.tensor([0.025, 0.975])).tolist()}


def mnist(count=40):
    folder = ASSETS / "vision/mnist"
    a = gzip.decompress((folder / "t10k-images-idx3-ubyte.gz").read_bytes())
    b = gzip.decompress((folder / "t10k-labels-idx1-ubyte.gz").read_bytes())
    magic, n, h, w = struct.unpack_from(">4I", a)
    if (magic, n, h, w) != (2051, 10000, 28, 28) or struct.unpack_from(">2I", b) != (2049, n):
        raise ValueError("Unexpected MNIST test format")
    truth = torch.frombuffer(bytearray(b[8:]), dtype=torch.uint8).long()
    indices = sample(truth, count, 97063)
    raw = torch.frombuffer(bytearray(a[16:]), dtype=torch.uint8).reshape(n, 1, h, w)[indices].float() / 255
    reduced = torch.nn.functional.adaptive_avg_pool2d(raw, (8, 8)).flatten(1)
    return reduced, truth[indices], indices


def save(exp, name):
    path = ROOT / "checkpoints" / name
    if not path.exists():
        exp.model.save_pretrained(path)
        exp.tokenizer.save_pretrained(path)
    return str(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "rescreen", "vision", "scope", "joint"))
    args = parser.parse_args()
    exp = Experiment()
    base = snapshot(exp)
    basis, _ = carrier_basis(exp)
    scope = PackedScope(exp, basis)
    video = GeometricVision(exp, basis)
    cohort, indices = fresh_text()
    questions = fresh_scope()
    cal = text_splits()
    dev_text = cal["development"][:40]
    dev_host = sentence_losses(exp, dev_text)
    host = sequence_batches(exp, cal["carrier"])
    dev_scope = scope_splits()["development"]
    train, train_labels = load_digits("optdigits.tra")
    test, test_labels = load_digits("optdigits.tes")
    old = json.loads(Path("results/vision/pilot.json").read_text(encoding="utf-8"))
    prior = json.loads(Path("results/interference/vision.json").read_text(encoding="utf-8"))
    bank = torch.tensor(old["gallery_indices"])
    gallery, labels = train[bank], train_labels[bank]
    di = sample(train_labels, 9, 178913, torch.cat((bank, sample(train_labels, 5, 252, bank))))
    vi = torch.tensor(fresh_vision_indices(len(test)))
    x, y = test[vi], test_labels[vi]
    previous = Path(prior["arms"]["selected"]["checkpoint"])
    immutable = {str(file): hash_file(file) for file in (previous / "model.safetensors", previous / "raw_pixel_layout.json",
                                                         Path("results/scope/compact_checkpoint/model.safetensors"))}
    report = {"cpu_ids": CPU_IDS, "parameter_count": sum(p.numel() for p in exp.model.parameters()),
              "preserved": immutable, "text_indices": indices, "optdigits_indices": vi.tolist()}
    if args.stage == "screen":
        records = []
        for amplitude, level, emission in ((1024, 1.5, 100000), (2048, 2, 220000), (2048, 5, 150000),
                                           (4096, 3, 550000), (4096, 8, 350000), (4096, 1, 1200000)):
            exp.model.load_state_dict(base)
            result = scope.install(host, "joint", amplitude, level, emission)
            scored = scope.evaluate(dev_scope, amplitude)
            text = text_result(sentence_losses(exp, dev_text), dev_host)
            records.append({"amplitude": amplitude, "level": level, "emission": emission, "accuracy": scored["correct"],
                            "greedy": scored["greedy_correct"], "ppl_ratio": text["ppl_ratio"], "internal": result})
            print("scope screen", amplitude, level, emission, scored["correct"], scored["greedy_correct"], text["ppl_ratio"], flush=True)
        report["scope_development"] = records
        report["scope_selected"] = max(records, key=lambda row: (row["ppl_ratio"] <= 1.05, row["greedy"], -row["ppl_ratio"]))
        write(ROOT / "design.json", report)
        frames = []
        for strength, cutoff in ((0, 5.3), (0.45, 5.3), (0.9, 5.3), (1.2, 5.3), (0.9, 4.5), (0.9, 6.0)):
            exp.model.load_state_dict(base)
            spec = {"strength": strength, "cutoff": cutoff, "gain": 355 if strength else 350, "method": "joint"}
            geometry = video.install_geometry(gallery, labels, host, spec)
            plain = video.evaluate(train[di], train_labels[di])
            moved = video.evaluate(shift(train[di], 0, 1), train_labels[di])
            pp = text_result(sentence_losses(exp, dev_text), dev_host)["ppl_ratio"]
            frames.append({"spec": spec, "accuracy": plain["correct"], "shifted": moved["correct"],
                           "greedy": plain["greedy_correct"], "ppl_ratio": pp, "geometry": geometry})
            print("visual screen", strength, cutoff, plain["correct"], moved["correct"], pp, flush=True)
        report["vision_development"] = frames
        report["visual_selected"] = max(frames, key=lambda row: (row["ppl_ratio"] <= 1.05,
                                                                  row["accuracy"] + 0.45 * row["shifted"], -row["ppl_ratio"]))
        report["feature_only_selected"] = max((frame for frame in frames if frame["spec"]["strength"]),
                                              key=lambda row: (row["ppl_ratio"] <= 1.05,
                                                               row["accuracy"] + 0.45 * row["shifted"], -row["ppl_ratio"]))
        write(ROOT / "design.json", report)
        return
    design = json.loads((ROOT / "design.json").read_text(encoding="utf-8"))
    shape = design["scope_selected"]
    if args.stage == "rescreen":
        extra = []
        for compact, level, gain in ((False, 8, 1600000), (False, 8, 4000000), (True, 3, 350000),
                                     (True, 6, 500000), (True, 8, 800000), (True, 8, 2000000)):
            exp.model.load_state_dict(base)
            geometry = scope.install(host, "joint", 4096, level, gain, compact=compact)
            measured = scope.evaluate(dev_scope, 4096)
            text = text_result(sentence_losses(exp, dev_text), dev_host)
            extra.append({"amplitude": 4096, "level": level, "emission": gain, "compact": compact,
                          "greedy": measured["greedy_correct"], "accuracy": measured["correct"],
                          "ppl_ratio": text["ppl_ratio"], "internal": geometry})
            print("scope rescreen", compact, level, gain, measured["correct"], measured["greedy_correct"], text["ppl_ratio"], flush=True)
        design["scope_rescreen"] = extra
        design["scope_selected"] = max([shape] + extra, key=lambda row: (row["ppl_ratio"] <= 1.05,
                                                                         row["greedy"], -row["ppl_ratio"]))
        write(ROOT / "design.json", design)
        return
    spec = design["feature_only_selected"]["spec"]
    native_text = sentence_losses(exp, cohort)
    report["base_text"] = text_result(native_text)
    if args.stage == "scope":
        checker = Scorer(exp)
        report["native_scope"] = scope_score(checker, questions)
        source = AutoModelForCausalLM.from_pretrained("results/scope/compact_checkpoint", local_files_only=True,
                                                      dtype=torch.float32, attn_implementation="eager").eval()
        exp.model.load_state_dict(source.state_dict())
        report["old_scope"] = scope_score(checker, questions) | {"text": text_result(sentence_losses(exp, cohort), native_text)}
        for method, name in (("joint", "scope"), ("conditional", "scope_singleton"), ("activation", "scope_energy")):
            exp.model.load_state_dict(base)
            g = scope.install(host, method, shape["amplitude"], shape["level"], shape["emission"], compact=shape.get("compact", False))
            report[name] = scope.evaluate(questions, shape["amplitude"]) | {
                "text": text_result(sentence_losses(exp, cohort), native_text), "installation": g}
            if name == "scope":
                report[name]["checkpoint"] = save(exp, "scope")
                report[name]["reversed_lexical_events"] = scope.evaluate(questions[:128], shape["amplitude"], scramble=True)
            print(name, report[name]["correct"], report[name]["greedy_correct"], report[name]["text"]["ppl_ratio"], flush=True)
    elif args.stage == "vision":
        frozen = AutoModelForCausalLM.from_pretrained(previous, local_files_only=True, dtype=torch.float32,
                                                      attn_implementation="eager").eval()
        exp.model.load_state_dict(frozen.state_dict())
        ref = video.evaluate(x, y)
        reference_translated = video.evaluate(shift(x, 0, 1), y)
        report["preserved_autonomous"] = {"clean": ref, "shift": reference_translated,
                                          "text": text_result(sentence_losses(exp, cohort), native_text)}
        image, image_y, image_indices = mnist()
        report["mnist_indices"] = image_indices.tolist()
        report["preserved_autonomous"]["mnist"] = video.evaluate(image, image_y)
        for method in ("joint", "conditional", "activation", "magnitude"):
            exp.model.load_state_dict(base)
            geo = video.install_geometry(gallery, labels, host, spec | {"method": method})
            measured = video.evaluate(x, y)
            moved = video.evaluate(shift(x, 0, 1), y)
            report[method] = {"clean": measured, "shift": moved, "text": text_result(sentence_losses(exp, cohort), native_text),
                              "clean_vs_autonomous": stats_ratio(measured["predictions"], ref["predictions"], y),
                              "shift_vs_autonomous": stats_ratio(moved["predictions"], reference_translated["predictions"], y), "installation": geo}
            if method == "joint":
                report[method]["checkpoint"] = save(exp, "vision")
                report[method]["mnist"] = video.evaluate(image, image_y)
                report[method]["prompted_digits"] = video.evaluate(x[:150], y[:150], "Write the number shown in this image as a digit:")
                report[method]["reasoning"] = video.reasoning([None] * 150, y[:150], images=x[:150])
            print(method, measured["correct"], moved["correct"], report[method]["text"]["ppl_ratio"], flush=True)
    else:
        from fixed_capacity import bind_joint
        from preservation import image_batches

        protected_scope = image_batches(scope.pack(dev_scope, shape["amplitude"]))
        protected_vision = image_batches(video.pack(train[di][:40]))
        scope_code = scope.programs(shape["level"], shape["emission"], shape.get("compact", False))
        visual_code = video.programs(gallery, labels, spec)
        for policy in ("sequential", "coallocated"):
            exp.model.load_state_dict(base)
            if policy == "sequential":
                first = scope.install(host, "joint", shape["amplitude"], shape["level"], shape["emission"], compact=shape.get("compact", False))
                occupied = {int(key): value["slots"] for key, value in first.items() if key.isdigit()}
                second = video.install_geometry(gallery, labels, host + protected_scope, spec, occupied=occupied)
                installation = {"scope": first, "vision": second}
            else:
                installation = {}
                for layer, (scope_program, visual_program) in enumerate(zip(scope_code, visual_code, strict=True), start=4):
                    installation[str(layer)] = bind_joint(exp, layer, [scope_program | {"also_protect": protected_vision},
                                                                         visual_program | {"also_protect": protected_scope}], host)
            report[policy] = {"scope": scope.evaluate(questions, shape["amplitude"]), "visual": video.evaluate(x, y),
                              "text": text_result(sentence_losses(exp, cohort), native_text),
                              "checkpoint": save(exp, f"joint_{policy}"), "installation": installation}
            print(policy, report[policy]["scope"]["greedy_correct"], report[policy]["visual"]["correct"],
                  report[policy]["text"]["ppl_ratio"], flush=True)
    assert {path: hash_file(path) for path in immutable} == immutable
    assert torch.equal(base["embed_out.weight"], exp.model.embed_out.weight)
    write(ROOT / f"{args.stage}.json", report)


if __name__ == "__main__":
    main()
