"""Assemble frozen installations once, then evaluate swaps without calibration."""

import argparse
import json
import os
from pathlib import Path

from arr_followup import execution
from cpu_class_transport import Transport, answer_scores
from cpu_confirm_transport import Confirmation
from cpu_placement import HERE, text_panels
from cpu_transport import components
from inference import torch
from multimodal_hosts import StudyHost, read
from replication_core import sentence_batches, text_nll
from replication_inventory import digest
from replication_study import pair_text


PROTOCOL = HERE / "frozen_followup_protocol.json"


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def require_cpu():
    if torch.get_num_threads() != 2 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("Expected two CPU threads and one inter-op thread")
    if os.name != "nt" and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Model evaluation must run on a Slurm compute node")


def panel_inputs():
    panel = torch.load(HERE / "placement_inputs.pt", map_location="cpu", weights_only=True)
    if panel["cohorts"] != read(HERE / "placement_cohorts.json"):
        raise ValueError("Development panel differs from its manifest")
    return panel, read(HERE / "confirmation_story_panel.json")


@torch.inference_mode()
def prepare_bank(bank, output):
    require_cpu()
    p = read(PROTOCOL)
    original = Path("runs") / str(p["route_b_job"])
    summary, manifest = original / "summary.json", HERE / "confirmation_cohorts.json"
    if digest(summary) != p["route_b_summary_sha256"] or digest(manifest) != p["cohort_sha256"]:
        raise ValueError("Frozen confirmation inputs changed")
    cohorts = read(manifest)
    if digest(Path("assets/vision/optdigits.tra")) != cohorts["training_source_sha256"]:
        raise ValueError("OptDigits input changed")
    archive = read(original / f"{bank}.json")
    panel, story_panel = panel_inputs()
    confirm = read(HERE / "confirmation_followup_protocol.json")
    selected = {"calibration": p["f3"]["calibration"], "alpha": p["f3"]["alpha"], "gain": p["gain"]}
    c = Confirmation(confirm, bank, panel, cohorts, story_panel, selected)
    d2 = c.reference()
    if archive["passed"]:
        saved = torch.load(original / f"{bank}.pt", map_location="cpu", weights_only=True)
        torch.testing.assert_close(d2, saved["value_delta"], rtol=0, atol=0)
        if saved["value_rows"] != [c.span.start, c.span.stop] or saved["slot_ids"] != c.slot_ids:
            raise ValueError("The archived edit addresses different rows")
        d2 = saved["value_delta"]
    if archive["slot_ids"] != c.slot_ids:
        raise ValueError("Recipient prototype slots changed")
    with c.value_edit(d2):
        local, teacher = c.local(c.bank_labels, c.raster)
        normal = answer_scores(c.host, c.raster, c.prompts[0], c.digits)[0]
        with c.permuted(p["shifts"][0]):
            changed = answer_scores(c.host, c.raster, c.prompts[0], c.digits)[0]
    n_delays = len(c.prompts[0]["delays"])
    if (teacher.tolist() != archive["token_ids"]["teacher"]
            or normal.tolist() != archive["token_ids"]["image"][:n_delays]
            or changed.tolist() != archive["causal_shifts"][str(p["shifts"][0])]["top_ids"][:n_delays]):
        raise ValueError("The frozen diagonal replay changed")
    c.host.verify_head()
    places = read(HERE / "placement_protocol.json")["placements"]["one_block_earlier"]
    marker_only = c.image(torch.zeros_like(c.pixels[:1]), c.source.vision.mode)
    bundle = {"bank": bank, "protocol_sha256": digest(PROTOCOL), "source_sha256": c.host.identity["sha256"],
              "recipient_record_sha256": digest(original / f"{bank}.json"),
              "execution": execution() | {"torch": str(torch.__version__)},
              "deltas": {"D2": d2, "CF": c.delta}, "places": places,
              "mlp": {i: {k: v.clone() for k, v in c.host.blocks[i].mlp.state_dict().items()} for i in places},
              "slots": c.slots, "bank_labels": c.bank_labels, "per_class": c.per_class,
              "span": [c.span.start, c.span.stop], "raster": c.raster, "marker": marker_only,
              "truth": c.truth, "teacher": teacher, "local": local, "digits": c.digits, "image_ids": c.ids,
              "prompts": c.prompts}
    with output.open("xb") as stream:
        torch.save(bundle, stream)
    print(bank, "diagonal replay exact", "archived delta" if archive["passed"] else "reconstructed delta", flush=True)


class FrozenRecipient(Transport):
    def __init__(self, bundle, retention=True):
        self.bundle = bundle
        self.host = host = StudyHost(read(PROTOCOL)["host"])
        if bundle["source_sha256"] != host.identity["sha256"] or bundle["protocol_sha256"] != digest(PROTOCOL):
            raise ValueError("Held-fixed checkpoint or follow-up protocol changed")
        if retention:
            panel, story = panel_inputs()
            self.text = text_panels(host, panel)
            self.story_tokens = sentence_batches(host, story["texts"])
            self.story_before, self.story_counts = text_nll(host, self.story_tokens)
        for i, state in bundle["mlp"].items():
            host.blocks[i].mlp.load_state_dict(state, strict=True)
        self.block = host.blocks[bundle["places"][1]]
        for name in ("slots", "bank_labels", "per_class", "digits", "raster", "truth", "prompts"):
            setattr(self, name, bundle[name])
        _, attention, _, groups = components(host)
        head = read(PROTOCOL)["head"]
        if groups != 1 or bundle["span"] != [head * attention.head_dim, (head + 1) * attention.head_dim]:
            raise ValueError("Editable rows do not match the frozen value head")
        self.span = slice(*bundle["span"])
        self.v_proj = attention.v_proj
        self.native = self.v_proj.weight[self.span].clone()
        host.verify_head()

    def corpus_retention(self):
        panels = self.text()
        after, _ = text_nll(self.host, self.story_tokens)
        panels["domain_reserved"] = pair_text(after, self.story_before, self.story_counts)
        return panels

    def suffixes(self):
        return torch.cat([answer_scores(self.host, self.raster, prompt, self.digits)[0] for prompt in self.prompts])


def load_bank(folder, bank):
    path = folder / f"{bank}.pt"
    # Early replay bundles stored PyTorch's version as a string subclass.
    from torch.torch_version import TorchVersion
    with torch.serialization.safe_globals([TorchVersion]):
        result = torch.load(path, map_location="cpu", weights_only=True)
    if result["bank"] != bank or result["protocol_sha256"] != digest(PROTOCOL):
        raise ValueError(f"Wrong frozen package {path}")
    return result


@torch.inference_mode()
def transplant(bank, arm, folder, output):
    require_cpu()
    p = read(PROTOCOL)
    recipient = load_bank(folder, bank)
    c = FrozenRecipient(recipient)
    archive = read(Path("runs") / str(p["route_b_job"]) / f"{bank}.json")
    if recipient["recipient_record_sha256"] != digest(Path("runs") / str(p["route_b_job"]) / f"{bank}.json"):
        raise ValueError("Archived diagonal differs from its checked reconstruction")
    baseline_teacher = recipient["teacher"]
    trials = {}
    for donor in p["banks"]:
        if donor == bank and arm == "D2":
            trials[donor] = {"top_ids": archive["token_ids"]["image"], "retention": archive["retention"],
                             "causal_shifts": archive["causal_shifts"], "archived_diagonal": True}
            continue
        package = load_bank(folder, donor)
        if package["image_ids"] != recipient["image_ids"] or package["span"] != recipient["span"]:
            raise ValueError("Source image order or value rows changed")
        with c.value_edit(package["deltas"][arm]):
            original = c.suffixes()
            local, teacher = c.local(c.bank_labels, c.raster)
            if not torch.equal(teacher, baseline_teacher):
                raise ValueError("Downstream value edit changed the upstream vote")
            retention = c.corpus_retention()
            shifts = {}
            for shift in p["shifts"]:
                with c.permuted(shift) as mapping:
                    changed_local, changed_teacher = c.local(mapping, c.raster)
                    changed = c.suffixes()
                new = (teacher + shift) % len(c.digits)
                target = c.digits[new]
                verified = (local == c.digits[teacher]) & (changed_local == target) & (changed_teacher == new)
                shifts[str(shift)] = {"top_ids": changed.tolist(), "verified": verified.tolist()}
        c.host.verify_head()
        trials[donor] = {"top_ids": original.tolist(), "retention": retention, "causal_shifts": shifts,
                         "archived_diagonal": False}
        print(arm, donor, "->", bank, float((original == c.digits[c.truth]).double().mean()), flush=True)
    write(output, {"recipient": bank, "arm": arm, "protocol_sha256": digest(PROTOCOL), "execution": execution(),
                   "digits": c.digits.tolist(), "labels": c.truth.tolist(), "image_ids": recipient["image_ids"],
                   "teacher": baseline_teacher.tolist(), "trials": trials})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="mode", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("bank")
    prep.add_argument("output", type=Path)
    test = commands.add_parser("swap")
    test.add_argument("bank")
    test.add_argument("arm", choices=("D2", "CF"))
    test.add_argument("folder", type=Path)
    test.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.mode == "prepare":
        prepare_bank(args.bank, args.output)
    else:
        transplant(args.bank, args.arm, args.folder, args.output)
