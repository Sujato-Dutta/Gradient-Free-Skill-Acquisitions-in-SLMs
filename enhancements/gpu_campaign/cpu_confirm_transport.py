"""Run exactly one frozen confirmation route on the sealed five-bank cohort."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np

from arr_followup import execution
from cpu_class_transport import Transport, answer_scores
from cpu_placement import HERE, prepare, source_programs, text_panels
from cpu_repair import gram, local_scores, muted_digit, protection, solve
from cpu_transport import collect, components, entries
from cpu_vote_probe import FIT_PROMPT
from inference import torch
from multimodal_hosts import OUT, StudyHost, read
from multimodal_study import trace
from replication_core import sentence_batches, text_nll
from replication_inventory import digest
from replication_study import active_apply, fit_bindings, pair_text
from summarize_causal_transitions import paired_ratio
from visual_pilot import load_digits


def freeze_text(output):
    p = read(HERE / "confirmation_followup_protocol.json")["additional_story_sample"]
    source = Path("assets/replication/arr_followup/tinystories_valid.txt")
    rows = [text.strip() for text in source.read_text(encoding="utf-8").split("<|endoftext|>") if text.strip()]
    used = set(read(HERE / "placement_cohorts.json")["domain_ids"]["tinystories"])
    calibration = {" ".join(rows[i].split()[:p["words_per_story"]]) for i in used}
    eligible = {}
    for i, text in enumerate(rows):
        short = " ".join(text.split()[:p["words_per_story"]])
        if i not in used and short not in calibration:
            eligible.setdefault(short, i)
    selected = random.Random(p["seed"]).sample(list(eligible.items()), p["count"])
    data = {"source_sha256": digest(source), "source": source.as_posix(), "ids": [i for _, i in selected],
            "texts": [short for short, _ in selected], "protocol_sha256": digest(HERE / "confirmation_followup_protocol.json")}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


class Confirmation(Transport):
    def __init__(self, p, bank, panel, cohorts, story_panel, selected):
        self.protocol = read(HERE / "class_transport_protocol.json")
        self.repair = read(HERE / "repair_protocol.json")
        self.host = host = StudyHost(p["host"])
        self.text = text_panels(host, panel)
        self.story_tokens = sentence_batches(host, story_panel["texts"])
        self.story_before, self.story_counts = text_nll(host, self.story_tokens)
        self.vocab = vocab = read(OUT / host.name / "layout.json")["vocab"]
        self.digits = torch.tensor(vocab["digit"])
        self.source = src = source_programs()
        calibration = panel["calibration"]
        traces = trace(host, sentence_batches(host, calibration))
        places = read(HERE / "placement_protocol.json")["placements"]["one_block_earlier"]
        port, self.image, axis, recovery, grouping, programs, guards = prepare(host, src, traces, vocab, panel, places)
        self.pack = port.pack
        self.pixels, self.labels = load_digits("optdigits.tra")
        refs = sum(cohorts["banks_by_seed"][bank], [])
        self.ids = sum(cohorts["confirmation_ids_by_digit"], [])
        chosen = refs + self.ids
        group_size = cohorts["confirmation_per_digit"]
        if len(set(chosen)) != len(chosen) or not torch.equal(self.labels[self.ids], torch.arange(10).repeat_interleave(group_size)):
            raise ValueError("Confirmation dataset is not balanced and disjoint")
        if any(hashlib.sha256(bytes((self.pixels[i] * 16).to(torch.uint8).tolist())).hexdigest()
               != cohorts["raster_sha256"][str(i)] for i in chosen):
            raise ValueError("A confirmation raster differs from the audited manifest")
        self.bank_labels = self.labels[refs]
        _, digit = src.vision.programs(self.pixels[refs], self.bank_labels, src.spec)
        digit["writes"] = axis[:, self.bank_labels].T * src.spec["gain"]
        layer = places[1]
        fits, bindings, _, _ = fit_bindings(host, port, programs | {"digit": {layer: digit}}, grouping, traces, guards, recovery)
        active_apply(recovery, fits, bindings)
        self.block = host.blocks[layer]
        self.slots = fits[layer][0][:len(refs)]
        self.slot_ids = [fits[i][0].tolist() for i in places]
        writes = self.block.writes[:, self.slots]
        self.per_class = torch.stack([writes[:, self.bank_labels == i][:, 0] for i in range(10)], dim=1)
        if not torch.equal(writes, self.per_class[:, self.bank_labels]):
            raise ValueError("Unexpected within-class write differences")
        _, attention, projection, groups = components(host)
        if groups != 1:
            raise ValueError("Cannot isolate the selected value rows")
        head, dim = self.protocol["value_head"], attention.head_dim
        self.span = slice(head * dim, (head + 1) * dim)
        self.v_proj = attention.v_proj
        self.native = self.v_proj.weight[self.span].clone()
        self.decode = torch.linalg.pinv(projection.weight[:, self.span].T.double())
        construction = self.image(self.pixels[panel["cohorts"]["digit_roles"]["construction"]], src.vision.mode)
        apparel = self.image(panel["garment_guards"], src.basis[:, 8])
        operands = torch.rand((24, 6), generator=torch.Generator().manual_seed(16313), dtype=torch.float64) * 2 - 1
        self.guards = protection(host, self.v_proj, calibration, construction, apparel,
                                 port.pack(src.dot.pack(operands)), self.repair["d1"]["calibration_seed"])
        with muted_digit(self.block, self.slots):
            self.mute_fit = collect(host, construction, FIT_PROMPT, (0,), self.slots, self.bank_labels, False)
        self.fit = {}
        shifts = [0] if selected is None else sorted(set(self.protocol["calibrations"][selected["calibration"]]))
        for shift in shifts:
            with self.permuted(shift) as mapping:
                self.fit[shift] = collect(host, construction, FIT_PROMPT, (0,), self.slots, mapping, False)
        if selected is None:
            self.delta = self.reference()
        else:
            x, target, protect = self.objective(selected["calibration"], selected["alpha"])
            normal = gram(x) + self.protocol["protection_weight"] * protect
            self.delta = selected["gain"] * solve(normal, x.T @ target / len(x), self.protocol["relative_ridge"])
        self.raster = self.image(self.pixels[self.ids], src.vision.mode)
        self.truth = self.labels[self.ids]
        self.prompts = [{"question": form + cohorts["boundary"], "delays": p["delays"]}
                        for form in cohorts["confirmation_templates"]["identity"]]
        self.draws = np.random.default_rng(p["bootstrap_seed"]).integers(0, group_size, (p["bootstrap_draws"], 10, group_size))
        self.panel = panel

    def suffixes(self, raster):
        return torch.cat([answer_scores(self.host, raster, prompt, self.digits)[0] for prompt in self.prompts])

    def skills(self):
        src = self.source

        def pack_input(value, marker):
            return self.pack(value) if marker is None else self.image(value, marker)

        return local_scores(self.host, pack_input, src.vision.mode, src.basis[:, 8], src, self.panel,
                            self.pixels[self.ids], self.truth, self.vocab)

    def text_only(self):
        rows = []
        for prompt in self.prompts:
            for batch in entries(self.host, self.raster[:1], prompt["question"], prompt["delays"]):
                rows.append(self.host.head(self.host.forward(inputs_embeds=batch[:, 1:])[:, -1]).argmax(1))
        return torch.cat(rows)[:, None].expand(-1, len(self.ids))

    def interval(self, values, eligible=None):
        if eligible is None:
            eligible = torch.ones(len(self.ids), dtype=torch.bool)
        return paired_ratio((values.double() * eligible).sum(dim=0).numpy(), eligible.numpy() * values.shape[0], self.draws)

    def evaluate_confirm(self, p, route):
        truth, raster, digits = self.truth, self.raster, self.digits
        before = self.suffixes(raster)
        local_before = self.skills()
        with self.value_edit(self.delta):
            after = self.suffixes(raster)
            shuffled = self.suffixes(raster.roll(len(raster) // 10, dims=0))
            text_only = self.text_only()
            local, teacher = self.local(self.bank_labels, raster)
            with muted_digit(self.block, self.slots):
                muted = self.suffixes(raster)
            teacher_correct = (after == digits[teacher]).double()
            muted_loss = self.interval(teacher_correct - (muted == digits[teacher]).double())
            local_after = self.skills()
            retention = self.text()
            story_after, _ = text_nll(self.host, self.story_tokens)
            retention["domain_reserved"] = pair_text(story_after, self.story_before, self.story_counts)
            shifts = {}
            for shift in route["shifts"]:
                with self.permuted(shift) as mapping:
                    changed_local, changed_teacher = self.local(mapping, raster)
                    changed = self.suffixes(raster)
                intended = (teacher + shift) % len(digits)
                target = digits[intended]
                verified = (local == digits[teacher]) & (changed_local == target) & (changed_teacher == intended)
                follows = (changed == target).double()
                shifts[str(shift)] = {"verified_images": int(verified.sum()), "following": self.interval(follows, verified),
                                      "gain_vs_sham": self.interval(follows - (after == target).double(), verified),
                                      "top_ids": changed.tolist(), "verified": verified.tolist()}
        self.host.verify_head()
        correct = (after == digits[truth]).double()
        image = self.interval(correct)
        placement_gap = self.interval(correct - (before == digits[truth]).double())
        shuffled_gap = self.interval(correct - (shuffled == digits[truth]).double())
        gains = {task: (row["greedy"]["correct"] - local_before[task]["greedy"]["correct"]) / row["greedy"]["n"]
                 for task, row in local_after.items()}
        criteria = {"placement": placement_gap["ci95"][0] > 0, "shuffled": shuffled_gap["ci95"][0] > 0,
                    "mute": muted_loss["ci95"][0] > 0, "local": min(gains.values()) >= p["minimum_local_retention"],
                    "retention": max(r["ci95"][1] for r in retention.values()) <= p["maximum_ppl_ci95_upper"],
                    "shifts": all((r["gain_vs_sham"]["ci95"][0] or 0) > 0 for r in shifts.values())}
        if "minimum_retrieval" in route:
            criteria["retrieval"] = image["point"] >= route["minimum_retrieval"]
            criteria["strong_following"] = all((shifts[str(s)]["following"]["point"] or 0) >= route["minimum_primary_following"]
                                               for s in self.protocol["primary_shifts"])
        return {"passed": all(criteria.values()), "criteria": criteria, "accuracy": image, "placement_gain": placement_gap,
                "shuffled_gain": shuffled_gap, "muting_loss": muted_loss, "local_change": gains, "retention": retention,
                "text_only_accuracy": self.interval((text_only == digits[truth]).double()),
                "causal_shifts": shifts, "slot_ids": self.slot_ids,
                "token_ids": {"image": after.tolist(), "placement_only": before.tolist(), "shuffled": shuffled.tolist(),
                              "muted": muted.tolist(), "text_only": text_only[:, 0].tolist(), "teacher": teacher.tolist()}}


@torch.inference_mode()
def run(args):
    if torch.get_num_threads() != 2 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("Expected two CPU threads and one inter-op thread")
    if os.name != "nt" and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run cluster model evaluation on a Slurm compute node")
    path = HERE / "confirmation_followup_protocol.json"
    p = read(path)
    decision = read(args.decision)
    if decision["protocol_sha256"] != digest(HERE / "class_transport_protocol.json") or decision["n_configurations"] != 36:
        raise ValueError("Complete E2 decision required before opening confirmation")
    selected = decision["selected"]
    route = "route_b" if selected is None else "route_a"
    manifest = HERE / "confirmation_cohorts.json"
    if digest(manifest) != p["manifest_sha256"]:
        raise ValueError("Confirmation manifest differs from the frozen cohort")
    cohorts = read(manifest)
    if digest(Path("assets/vision/optdigits.tra")) != cohorts["training_source_sha256"]:
        raise ValueError("The sealed image source changed")
    panel = torch.load(args.panel, map_location="cpu", weights_only=True)
    if panel["cohorts"] != read(HERE / "placement_cohorts.json"):
        raise ValueError("The development manifest changed")
    story_panel = read(args.story_panel)
    if (story_panel["protocol_sha256"] != digest(path) or len(story_panel["ids"]) != p["additional_story_sample"]["count"]
            or set(story_panel["ids"]) & set(panel["cohorts"]["domain_ids"][p["host"]])):
        raise ValueError("Invalid reserved story panel")
    transport = Confirmation(p, args.bank, panel, cohorts, story_panel, selected)
    result = transport.evaluate_confirm(p, p[route])
    result.update({"route": route, "bank": args.bank, "execution": execution(), "protocol_sha256": digest(path),
                   "decision_sha256": digest(args.decision), "manifest_sha256": digest(manifest),
                   "additional_story_panel_sha256": digest(args.story_panel), "images": len(transport.ids)})
    if result["passed"]:
        with args.output.with_suffix(".pt").open("xb") as stream:
            torch.save({"value_delta": transport.delta, "value_rows": [transport.span.start, transport.span.stop],
                        "slot_ids": transport.slot_ids}, stream)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(route, args.bank, result["accuracy"], result["criteria"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_subparsers(dest="mode", required=True)
    freeze = options.add_parser("freeze-text")
    freeze.add_argument("output", type=Path)
    evaluate = options.add_parser("evaluate")
    evaluate.add_argument("bank", choices=("60101", "60103", "60107", "60109", "60113"))
    evaluate.add_argument("decision", type=Path)
    evaluate.add_argument("story_panel", type=Path)
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("--panel", type=Path, default=HERE / "placement_inputs.pt")
    args = parser.parse_args()
    if args.mode == "freeze-text":
        freeze_text(args.output)
    else:
        run(args)
