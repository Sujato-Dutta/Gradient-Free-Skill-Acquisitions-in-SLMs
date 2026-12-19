"""Gradient-free digit, garment, and arithmetic installations on the active four SLMs."""

import argparse
import hashlib
import time
from pathlib import Path

from inference import CPU_IDS, torch

from autonomous_vision import pack_pixels
from multimodal_data import GARMENTS, PROMPTS, garment_cohorts, retention_data
from multimodal_hosts import MODELS, OUT, StudyHost, generation_audit, read
from pilot import write
from replication_core import Port, Reconstruction, sentence_batches, text_inputs, text_nll
from replication_data import image_sets, reference_indices
from replication_export import changed_tensors, save_overlay
from replication_inventory import digest
from replication_programs import Programs
from replication_study import active_apply, fit_bindings, lexical_bench, pair_text, task_metrics


PROTOCOL = OUT / "protocol_v2.json"
SUITE = ("digit", "apparel", "dot", "joint")
DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def trace(host, batches=None, packed=None):
    captured = {layer: [[], [], []] for layer in host.blocks}
    handles, mask = [], None

    def capture(layer, stream):
        def hook(_module, args):
            matrix = args[0].transpose(0, 1) if host.name == "gptbert" else args[0]
            captured[layer][stream].append(matrix[mask].double())
        return hook

    for i, block in host.blocks.items():
        for index, module in enumerate((block.out, block.entry, block.norm)):
            handles.append(module.register_forward_pre_hook(capture(i, index)))
    try:
        if packed is None:
            for batch in batches:
                ids, mask = text_inputs(host, batch)
                host.forward(input_ids=ids)
        else:
            for group in packed.split(24):
                mask = torch.ones(group.shape[:2], dtype=torch.bool)
                host.forward(inputs_embeds=group)
    finally:
        for handle in handles:
            handle.remove()
    return {i: tuple(torch.cat(part) for part in streams) for i, streams in captured.items()}


class Experiments:
    def __init__(self, host, calibration, garments):
        self.source = source = Programs()
        self.host, self.port = host, Port(host, source.basis, calibration)
        self.garment_marker = source.basis[:, 8]
        self.digit_marker = source.vision.mode
        self.vocab = {"digit": [host.single((f" {k}", str(k), word)) for k, word in enumerate(DIGIT_WORDS)],
                      "apparel": [host.single(forms) for forms in GARMENTS.values()],
                      "dot": [host.single((" False", " false", "False", "false")),
                              host.single((" True", " true", "True", "true"))]}
        directions, self.lexical_margins = host.lexical(sum(self.vocab.values(), []))
        digits, clothes, boolean = directions.split((10, 4, 2), dim=1)
        refs = reference_indices(source.labels, 40)
        self.geometric, digit = source.vision.programs(source.training[refs], source.labels[refs], source.spec)
        raw_prototypes, guard_pixels, apparel_images, _, _ = garments
        types = torch.arange(4).repeat_interleave(8)
        _, apparel = source.vision.programs(raw_prototypes, types, source.spec)
        self.modal = {"digit": digit | {"writes": digits[:, source.labels[refs]].T * source.spec["gain"]},
                      "apparel": apparel | {"marker": self.garment_marker,
                                           "writes": clothes[:, types].T * source.spec["gain"]}}
        support = torch.stack(source.scope.directions)
        self.dot = {i: program | {"writes": (program["writes"] @ self.port.map.T if i == 4 else
                    program["writes"] @ torch.linalg.pinv(support) @ boolean.T)}
                    for i, program in source.dot_layers.items()}
        gen = torch.Generator().manual_seed(16309)
        uniform = torch.rand((240, 6), generator=gen, dtype=torch.float64) * 2 - 1
        corners = (0.7 + 0.3 * torch.rand((120, 6), generator=gen, dtype=torch.float64)) * (
            2 * torch.randint(0, 2, (120, 6), generator=gen).double() - 1)
        self.datasets = {"digit": {}, "apparel": {}, "dot": {}}
        for tag, (pixels, y, _) in image_sets().items():
            self.datasets["digit"][tag] = self.pack_visual(pixels, self.digit_marker), y
        for tag, pixels in apparel_images.items():
            self.datasets["apparel"][tag] = self.pack_visual(pixels, self.garment_marker), torch.arange(4).repeat_interleave(64)
        for tag, operands in (("uniform", uniform), ("corner", corners)):
            y = ((operands[:, :3] * operands[:, 3:]).sum(dim=1) > 0).long()
            self.datasets["dot"][tag] = self.port.pack(source.dot.pack(operands)), y
        holdout_digit = source.training[reference_indices(source.labels, 80)[::4]]
        guard_rng = torch.Generator().manual_seed(16313)
        guard_dot = torch.rand((24, 6), generator=guard_rng, dtype=torch.float64) * 2 - 1
        self.protect = {
            "digit": trace(host, packed=self.pack_visual(holdout_digit, self.digit_marker)),
            "apparel": trace(host, packed=self.pack_visual(guard_pixels, self.garment_marker)),
            "dot": trace(host, packed=self.port.pack(source.dot.pack(guard_dot))),
        }

    def pack_visual(self, pixels, marker):
        return self.port.pack(pack_pixels(pixels, self.source.vision.pixels, marker))

    def score(self, modes):
        return {mode: {name: task_metrics(self.host, packed, y, self.vocab[mode])
                       for name, (packed, y) in self.datasets[mode].items()} for mode in modes}

    def circuit(self, arm):
        if arm == "dot":
            return {"dot": self.dot}, {4: ["dot"], 5: ["dot"]}
        geometry = self.geometric | {"writes": self.geometric["writes"] @ self.port.map.T}
        if arm == "joint":
            geometry["marker"] = self.digit_marker + self.garment_marker
            specs = {"visual": {4: geometry}, "dot": self.dot} | {m: {5: p} for m, p in self.modal.items()}
            return specs, {4: ["visual", "dot"], 5: ["digit", "apparel", "dot"]}
        geometry["marker"] = self.modal[arm]["marker"]
        return {arm: {4: geometry, 5: self.modal[arm]}}, {4: [arm], 5: [arm]}

    def layout(self):
        return {"input_scale": self.port.scale, "map": self.port.map.tolist(), "vocab": self.vocab,
                "homogeneous_scale": self.port.homogeneous_scale,
                "homogeneous_axis": None if self.port.homogeneous is None else self.port.homogeneous.tolist(),
                "pixels": self.source.vision.pixels.tolist(), "digit_marker": self.digit_marker.tolist(),
                "garment_marker": self.garment_marker.tolist(), "dot_marker": self.source.dot.mode.tolist(),
                "dot_coordinates": self.source.dot.coords.tolist(), "dot_witness": self.source.dot.witness.tolist()}


def protocol():
    garments = garment_cohorts()
    calibration, heldout, language = retention_data()
    files = ("multimodal_study.py", "multimodal_hosts.py", "multimodal_data.py", "replication_core.py", "replication_study.py")
    return {"models": list(MODELS), "cpu_ids": CPU_IDS, "arms": SUITE,
            "amendment": "The reported Pythia arm tokens remain identical. Before any GPT-BERT edit, add a digit-word fallback because its tokenizer splits a numeral from its prepended space.",
            "source_hashes": {file: digest(Path(file)) for file in files},
            "fashion_train_ids": garments[-2].tolist(), "fashion_test_ids": garments[-1].tolist(),
            "text_hashes": [hashlib.sha256("\n".join(group).encode()).hexdigest() for group in (calibration, heldout)],
            "language_ids": {key: [row[-1] for row in rows] for key, rows in language.items()},
            "pretrained_inventory_sha256": digest(OUT / "inventory.json"),
            "joint": "shared visual feature layer plus separate digit and garment votes and a dot-product circuit",
            "retention": "paired 160-sentence EWT NLL and fixed language items; +5% PPL upper interval budget"}


def fit(host, task, arm, calibration, rebuild):
    programs, grouping = task.circuit(arm)
    fit, bindings, gates, elapsed = {}, {}, {}, 0.0
    for i, modes in grouping.items():
        protected = task.protect
        if "visual" in modes:
            # The shared extractor should respond to both visual markers, so protect the other mode only.
            protected = {"visual": {i: tuple(torch.cat((left, right)) for left, right in zip(
                         task.protect["digit"][i], task.protect["apparel"][i], strict=True))}, "dot": task.protect["dot"]}
        f, b, g, seconds = fit_bindings(host, task.port, programs, {i: modes}, calibration, protected, rebuild)
        fit.update(f)
        bindings.update(b)
        gates.update(g)
        elapsed += seconds
    return fit, bindings, gates, elapsed, programs, grouping


def short_generation(host):
    tokens = host.tokenizer(list(PROMPTS), add_special_tokens=False).input_ids
    results = []
    for prefix in tokens:
        ids = torch.tensor(prefix).unsqueeze(0)
        for _ in range(12):
            answer = host.head(host.forward(input_ids=ids)[:, -1]).argmax(dim=-1, keepdim=True)
            ids = torch.cat((ids, answer), dim=1)
        suffix = ids[0, len(prefix):].tolist()
        results.append({"ids": suffix, "continuation": host.tokenizer.decode(suffix)})
    return results


@torch.inference_mode()
def run(name):
    folder = OUT / name
    if (folder / "results.json").exists():
        print(name, "already complete", flush=True)
        return
    started = time.perf_counter()
    host = StudyHost(name)
    expected = read(OUT / "inventory.json")["models"][name]
    if any(expected[key] != host.identity[key] for key in host.identity):
        raise ValueError("Model differs from the verified inventory")
    train, held, language = retention_data()
    held = sentence_batches(host, held)
    calibration = trace(host, sentence_batches(host, train))
    task = Experiments(host, calibration, garment_cohorts())
    rebuild = {i: Reconstruction(host.blocks[i], values[0]) for i, values in calibration.items()}
    prep = time.perf_counter() - started
    original, counts = text_nll(host, held)
    native_language = lexical_bench(host, language)
    native = {"task": task.score(("digit", "apparel", "dot")), "language": native_language,
              "generation": short_generation(host), "ppl": float((original.sum() / counts.sum()).exp())}
    write(folder / "layout.json", task.layout())
    output = {"identity": host.identity, "setup_seconds": prep, "native": native, "lexical_margins": task.lexical_margins, "arms": {}}
    for arm in SUITE:
        path = folder / f"{arm}.json"
        if path.exists():
            output["arms"][arm] = read(path)
            continue
        began = time.perf_counter()
        host.reset()
        chosen, bindings, gates, duration, program, grouping = fit(host, task, arm, calibration, rebuild)
        active_apply(rebuild, chosen, bindings)
        host.verify_head()
        modes = tuple(task.datasets) if arm == "joint" else (arm,)
        scores = task.score(modes)
        active, _ = text_nll(host, held)
        check = {"tasks": scores, "active": pair_text(active, original, counts),
                 "slots": {str(i): len(p[0]) for i, p in chosen.items()}, "gate_calibration": gates,
                 "fit_seconds": duration, "overlay": save_overlay(folder / f"{arm}_overlay.safetensors", changed_tensors(host))}
        if arm == "joint":
            check["language"] = lexical_bench(host, language, native_language)
            check["generation"] = short_generation(host)
            check["causal_generation"] = generation_audit(host.model, host.tokenizer)
        if "apparel" in modes:
            layer = 5
            position = grouping[layer].index("apparel")
            start = sum(len(program[mode][layer]["rows"]) for mode in grouping[layer][:position])
            k = len(program["apparel"][layer]["rows"])
            targets = chosen[layer][0][start:start + k]
            original_writes = host.blocks[layer].writes[:, targets].clone()
            host.blocks[layer].writes[:, targets] = 0
            x, y = task.datasets["apparel"]["clean"]
            check["apparel_vote_knockout"] = task_metrics(host, x, y, task.vocab["apparel"])
            host.blocks[layer].writes[:, targets] = original_writes
        for i, plan in chosen.items():
            host.blocks[i].writes[:, plan[0]] = 0
        muted, _ = text_nll(host, held)
        check["matched_muted"] = pair_text(muted, original, counts)
        check["wall_seconds"] = time.perf_counter() - began
        host.verify_head()
        write(path, check)
        output["arms"][arm] = check
        print(name, arm, round(check["active"]["ppl_ratio"], 5),
              {k: {j: v["greedy"]["correct"] for j, v in out.items()} for k, out in scores.items()}, flush=True)
    write(folder / "results.json", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    if len(CPU_IDS) != 2 or torch.get_num_threads() != 2:
        raise RuntimeError("Use exactly two logical CPU cores")
    with torch.inference_mode():
        if args.stage == "plan":
            if PROTOCOL.exists():
                raise FileExistsError(PROTOCOL)
            write(PROTOCOL, protocol())
            print("Frozen multimodal protocol", digest(PROTOCOL), flush=True)
        else:
            if read(PROTOCOL) != read_json_safe(protocol()):
                raise ValueError("Frozen protocol drifted")
            for name in ([args.model] if args.model else MODELS):
                run(name)


def read_json_safe(value):
    import json
    return json.loads(json.dumps(value))


if __name__ == "__main__":
    main()
