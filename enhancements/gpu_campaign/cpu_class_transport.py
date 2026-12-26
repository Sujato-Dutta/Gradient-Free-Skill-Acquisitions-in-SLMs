"""Replay archived logits and screen class-consistent value transports."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

import numpy as np

from arr_followup import execution
from cpu_placement import HERE, prepare, source_programs, text_panels
from cpu_repair import d2_configurations, gram, local_scores, muted_digit, protection, solve, suffix
from cpu_transport import collect, components, entries
from cpu_vote_permutation import paired, read_local
from cpu_vote_probe import FIT_PROMPT
from inference import torch
from multimodal_hosts import OUT, StudyHost, read
from multimodal_study import trace
from replication_core import sentence_batches
from replication_inventory import digest
from replication_study import active_apply, fit_bindings
from visual_pilot import load_digits


@contextmanager
def swapped_writes(block, slots, writes):
    previous = block.writes[:, slots].clone()
    try:
        block.writes[:, slots] = writes
        yield
    finally:
        block.writes[:, slots] = previous


def answer_scores(host, raster, causal, digits):
    tops, requested = [], []
    for batch in entries(host, raster, causal["question"], causal["delays"]):
        logits = host.head(host.forward(inputs_embeds=batch)[:, -1])
        tops.append(logits.argmax(dim=1))
        requested.append(logits[:, digits])
    return torch.cat(tops).reshape(-1, len(raster)), torch.cat(requested).reshape(-1, len(raster), len(digits))


def class_targets(target, teacher, alpha):
    if alpha == 0:
        return target
    classes = teacher.unique(sorted=True)
    if len(classes) != 10:
        raise ValueError("The construction vote must cover all ten classes")
    means = torch.stack([target[teacher == c].mean(dim=0) for c in classes])
    norm = target.norm(dim=1, keepdim=True)
    center = means[teacher]
    center = center * (norm / center.norm(dim=1, keepdim=True).clamp_min(1e-12))
    mixed = target.lerp(center, alpha)
    return mixed * (norm / mixed.norm(dim=1, keepdim=True).clamp_min(1e-12))


class Transport:
    def __init__(self, bank, panel_path, runs, retention=True):
        self.runs, self.bank = runs, bank
        self.protocol_path = HERE / "class_transport_protocol.json"
        self.protocol = read(self.protocol_path)
        self.causal = read(HERE / "permutation_protocol.json")
        self.repair = read(HERE / "repair_protocol.json")
        placement = HERE / "placement_protocol.json"
        panel = torch.load(panel_path, map_location="cpu", weights_only=True)
        cohort = panel["cohorts"]
        if (cohort != read(HERE / "placement_cohorts.json") or cohort["protocol_sha256"] != digest(placement)
                or cohort["optdigits_train_sha256"] != digest(Path("assets/vision/optdigits.tra"))):
            raise ValueError("The staged development inputs differ from the frozen manifest")
        self.panel, self.cohort = panel, cohort
        self.host = host = StudyHost(self.protocol["host"])
        self.text = text_panels(host, panel) if retention else None
        self.vocab = vocab = read(OUT / host.name / "layout.json")["vocab"]
        self.digits = torch.tensor(vocab["digit"])
        self.source = src = source_programs()
        calibration = panel["calibration"]
        traces = trace(host, sentence_batches(host, calibration))
        places = read(placement)["placements"]["one_block_earlier"]
        port, self.image, axis, recovery, grouping, programs, guards = prepare(host, src, traces, vocab, panel, places)
        self.pack = port.pack
        pixels, labels = load_digits("optdigits.tra")
        refs = cohort["digit_banks"][bank]
        self.labels, self.pixels = labels, pixels
        self.ids = cohort["digit_roles"]
        self.rasters = {name: self.image(pixels[ids], src.vision.mode) for name, ids in self.ids.items()}
        self.bank_labels = labels[refs]
        _, digit = src.vision.programs(pixels[refs], self.bank_labels, src.spec)
        digit["writes"] = axis[:, self.bank_labels].T * src.spec["gain"]
        layer = places[1]
        fits, bindings, _, _ = fit_bindings(host, port, programs | {"digit": {layer: digit}}, grouping, traces, guards, recovery)
        expected = read(runs / "3712433" / "tinystories.json")["results"]["one_block_earlier"][bank]
        if [fits[i][0].tolist() for i in places] != expected["slot_indices"]:
            raise ValueError("Earlier placement slot sequence changed")
        active_apply(recovery, fits, bindings)
        self.block = host.blocks[layer]
        self.slots = fits[layer][0][:len(refs)]
        writes = self.block.writes[:, self.slots]
        self.per_class = torch.stack([writes[:, self.bank_labels == i][:, 0] for i in range(10)], dim=1)
        if not torch.equal(writes, self.per_class[:, self.bank_labels]):
            raise ValueError("Prototype writes must be identical within each class")
        _, attention, projection, groups = components(host)
        if groups != 1:
            raise ValueError("The selected value rows must be exclusive to one attention head")
        head, dim = self.protocol["value_head"], attention.head_dim
        self.span = slice(head * dim, (head + 1) * dim)
        self.v_proj = attention.v_proj
        self.native = self.v_proj.weight[self.span].clone()
        self.decode = torch.linalg.pinv(projection.weight[:, self.span].T.double())
        examples = self.rasters["construction"]
        apparel = self.image(panel["garment_guards"], src.basis[:, 8])
        operands = torch.rand((24, 6), generator=torch.Generator().manual_seed(16313), dtype=torch.float64) * 2 - 1
        self.guards = protection(host, self.v_proj, calibration, examples, apparel,
                                 port.pack(src.dot.pack(operands)), self.repair["d1"]["calibration_seed"])
        with muted_digit(self.block, self.slots):
            self.mute_fit = collect(host, examples, FIT_PROMPT, (0,), self.slots, self.bank_labels, False)
        self.fit = {}
        for shift in sorted({s for arm in self.protocol["calibrations"].values() for s in arm} if retention else {0}):
            with self.permuted(shift) as mapping:
                self.fit[shift] = collect(host, examples, FIT_PROMPT, (0,), self.slots, mapping, False)
        selection_labels = labels[self.ids["selection"]]
        if not torch.equal(selection_labels, torch.arange(10).repeat_interleave(20)):
            raise ValueError("Expected balanced selection labels in frozen order")
        self.draws = np.random.default_rng(self.causal["bootstrap_seed"]).integers(
            0, 20, (self.causal["bootstrap_draws"], 10, 20))
        self.host.verify_head()

    @contextmanager
    def permuted(self, shift):
        mapping = (self.bank_labels + shift) % len(self.digits)
        with swapped_writes(self.block, self.slots, self.per_class[:, mapping]):
            yield mapping

    @contextmanager
    def value_edit(self, delta):
        self.v_proj.weight[self.span] = self.native + delta.T.float()
        try:
            yield
        finally:
            self.v_proj.weight[self.span] = self.native

    def objective(self, calibration, alpha):
        # Cache the identity rows; concatenation gives both arms equal row weight.
        active = [self.fit[shift] for shift in self.protocol["calibrations"][calibration]]
        x = torch.cat([a["before_attention_image"] for a in active]).double()
        raw = torch.cat([(a["after_prototypes_image"].double() - self.mute_fit["after_prototypes_image"].double())
                         @ self.decode for a in active])
        classes = torch.cat([a["vote"].argmax(dim=1) for a in active])
        target = class_targets(raw, classes, alpha)
        muted = self.mute_fit["before_attention_image"].double()
        fraction = self.protocol["muted_gram_weight_within_protection"]
        protect = (1 - fraction) * gram(self.guards) + fraction * gram(muted)
        return x, target, protect

    def reference(self):
        sweep = read(HERE / "low_gain_protocol.json")
        spec = self.repair["d2"] | {"protection_weight": [sweep["protection_weight"]],
                                    "relative_ridge": [sweep["relative_ridge"]], "gain": [1 / 32]}
        _, _, _, delta = next(d2_configurations(
            self.host, self.fit[0], self.mute_fit, self.guards, sweep["value_head"], spec))
        return delta

    def local(self, mapping, raster):
        classes = torch.nn.functional.one_hot(mapping, num_classes=10).float()
        return read_local(self.host, raster, self.block, self.slots, classes)

    def causality(self, shifts, role="selection"):
        raster = self.rasters[role]
        host, digits = self.host, self.digits
        local, teacher = self.local(self.bank_labels, raster)
        original, logits = answer_scores(host, raster, self.causal, digits)
        with muted_digit(self.block, self.slots):
            muted, _ = answer_scores(host, raster, self.causal, digits)
        all_images = torch.ones_like(teacher, dtype=torch.bool)
        removal = paired((original == digits[teacher]).double() - (muted == digits[teacher]).double(),
                         all_images, self.draws)
        rows = {}
        for shift in shifts:
            with self.permuted(shift) as mapping:
                new_local, new_teacher = self.local(mapping, raster)
                changed, changed_logits = answer_scores(host, raster, self.causal, digits)
            intended = (teacher + shift) % len(digits)
            expected = digits[intended]
            verified = (local == digits[teacher]) & (new_local == expected) & (new_teacher == intended)
            follows, sham = changed == expected, original == expected
            idx = torch.arange(len(teacher))
            margins = [part[:, idx, intended] - part[:, idx, teacher] for part in (logits, changed_logits)]
            rows[str(shift)] = {
                "verified_images": int(verified.sum()), "following": paired(follows.double(), verified, self.draws),
                "gain_vs_sham": paired(follows.double() - sham.double(), verified, self.draws),
                "original_margin": margins[0].tolist(), "permuted_margin": margins[1].tolist(),
                "permuted_token_ids": changed.tolist(), "permuted_local_ids": new_local.tolist(),
                "permuted_teacher": new_teacher.tolist()}
        host.verify_head()
        return {"original_token_ids": original.tolist(), "teacher": teacher.tolist(), "local_ids": local.tolist(),
                "muted_token_ids": muted.tolist(), "removal_loss": removal, "shifts": rows}

    def replay(self):
        path = self.runs / "3713050" / f"tinystories-{self.bank}.json"
        saved = read(path)
        with self.value_edit(self.reference()):
            result = self.causality(self.protocol["primary_shifts"])
        for key, archive_key in (("teacher", "teacher"), ("local_ids", "local_ids"),
                                 ("original_token_ids", "baseline_suffix_ids"),
                                 ("muted_token_ids", "digit_writes_muted_suffix_ids")):
            if result[key] != saved[archive_key]:
                raise ValueError(f"Reference replay diverged from the archived {key}")
        for shift, row in result["shifts"].items():
            for key in ("permuted_token_ids", "permuted_local_ids", "permuted_teacher"):
                if row[key] != saved["permutations"][shift][key]:
                    raise ValueError(f"Reference replay diverged from archived {shift}/{key}")
        return result | {"pilot_sha256": digest(path)}

    def evaluate(self, delta):
        start = time.perf_counter()
        p = self.protocol
        ids = self.ids["pilot"]
        raster, truth = self.rasters["pilot"], self.labels[ids]
        with self.value_edit(delta):
            controls = {c: suffix(self.host, raster, truth, self.digits, self.repair, c)
                        for c in ("image", "shuffled", "text_only")}
            def rate(condition):
                score = controls[condition]
                return score["unrestricted"] / score["n"]
            accuracy, gap = rate("image"), rate("image") - rate("shuffled")
            causal = self.causality(p["primary_shifts"] + p["heldout_development_shifts"])
            low = read(self.runs / "3713033" / f"tinystories-{self.bank}.json")
            baseline = next(row["local"] for row in low["trials"] if row["config"]["gain"] == 0)
            src = self.source
            def pack_input(value, marker):
                return self.pack(value) if marker is None else self.image(value, marker)

            local = local_scores(self.host, pack_input, src.vision.mode, src.basis[:, 8], src, self.panel,
                                 self.pixels[ids], truth, self.vocab)
            losses = {key: (baseline[key]["greedy"]["correct"] - row["greedy"]["correct"]) / row["greedy"]["n"]
                      for key, row in local.items()}
            retention = self.text()
            self.host.verify_head()
        primary = [causal["shifts"][str(shift)]["following"]["point"] for shift in p["primary_shifts"]]
        checks = {
            "accuracy": accuracy >= p["minimum_pilot_accuracy"], "shuffled_gap": gap >= p["minimum_pilot_gap_vs_shuffle"],
            "primary_following": all(value is not None and value >= p["minimum_verified_following_primary"] for value in primary),
            "positive_shift_transfer": all((row["gain_vs_sham"]["ci95"][0] or 0) > 0 for row in causal["shifts"].values()),
            "muting_loss": (causal["removal_loss"]["ci95"][0] or 0) > 0,
            "skills": max(losses.values()) <= p["maximum_local_loss"],
            "retention": max(row["ci95"][1] for row in retention.values()) <= p["maximum_ppl_ci95_upper"]}
        return {"trials_seconds": time.perf_counter() - start, "accuracy": accuracy, "shuffled_gap": gap, "checks": checks,
                "passed": all(checks.values()), "suffix": controls, "causal": causal, "local": local, "local_loss": losses,
                "retention": retention, "edit_frobenius_norm": float(delta.norm())}


@torch.inference_mode()
def run(args):
    if torch.get_num_threads() != 2 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("Expected two CPU threads and one inter-op thread")
    if os.name != "nt" and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run cluster model evaluation on a Slurm compute node")
    transport = Transport(args.bank, args.panel, args.runs, retention=args.mode != "replay")
    result = {"bank": args.bank, "host": transport.host.name, "execution": execution(),
              "panel_sha256": digest(args.panel), "protocol_sha256": digest(transport.protocol_path)}
    if args.mode == "replay":
        result["reference"] = transport.replay()
    else:
        p = transport.protocol
        x, target, protect = transport.objective(args.mode, args.alpha)
        normal = gram(x) + p["protection_weight"] * protect
        start = time.perf_counter()
        solution = solve(normal, x.T @ target / len(x), p["relative_ridge"])
        result.update(calibration=args.mode, alpha=args.alpha, solve_seconds=time.perf_counter() - start, trials=[])
        for gain in p["gains"]:
            trial = transport.evaluate(gain * solution)
            result["trials"].append({"gain": gain, **trial})
            print(args.bank, args.mode, args.alpha, gain, trial["accuracy"], trial["checks"], flush=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", choices=("60013", "60017"))
    parser.add_argument("mode", choices=("replay", "identity", "counterfactual"))
    parser.add_argument("alpha", type=float, choices=(0.0, 0.5, 1.0))
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--panel", type=Path, default=HERE / "placement_inputs.pt")
    run(parser.parse_args())
