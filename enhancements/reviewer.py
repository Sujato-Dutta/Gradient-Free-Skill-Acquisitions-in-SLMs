"""Matched slot comparisons, bounded capacity sweeps, and weight-norm audits."""

import argparse

from arr_followup import (TASK_KEYS, bind_bank, domain_text, execution, get_state, overlay, primary,
                          reference_indices, slim_text)
from inference import torch
from multimodal_data import fashion, garment_cohorts
from multimodal_robustness import conventional, matched_banks
from multimodal_study import fit
from replication_core import sentence_batches, text_nll
from replication_data import image_sets
from replication_inventory import digest
from replication_study import active_apply
from validation_data import reduced
from visual_pilot import load_digits

from data import HERE, read, write_once


PLAN = HERE / "reviewer_protocol.json"
OUT = HERE / "reviewer_results"
HOSTS = ("pythia", "gptbert", "tinystories", "babyllama")


class TextPanels:
    def __init__(self, host, held):
        matched = domain_text(host.name)
        if matched is None:
            raise RuntimeError(f"Missing in-domain evaluation for {host.name}")
        source, ids, domain = matched
        self.provenance = {"file": source.name, "ids": ids, "sha256": digest(source)}
        self.tokens = {"ewt": held, "domain": sentence_batches(host, domain)}
        self.native = {name: text_nll(host, panel) for name, panel in self.tokens.items()}

    def compare(self, host):
        return {name: slim_text(text_nll(host, panel)[0], *self.native[name])
                for name, panel in self.tokens.items()}


def context(name):
    host, task, recovery, traces, guard, held = get_state(name)
    return host, task, recovery, traces, guard, TextPanels(host, held)


def report(host, results, name):
    return {"host": host.name, "name": name, "execution": execution(), "protocol_sha256": digest(PLAN), **results}


@torch.inference_mode()
def slot_controls(name):
    host, task, recoveries, traces, _, text = context(name)
    plan = read(PLAN)
    starts = {i: recovery.order.clone() for i, recovery in recoveries.items()}
    arms = [("conditional", None), ("magnitude", None)] + [
        ("random", seed) for seed in plan["slot_comparison"]["random_seeds"]]
    for method, seed in arms:
        label = method if seed is None else f"{method}_{seed}"
        path = OUT / name / f"selection_{label}.json"
        if path.exists():
            continue
        host.reset()
        for i, recovery in recoveries.items():
            if method == "conditional":
                recovery.order = starts[i]
            elif method == "magnitude":
                recovery.order = recovery.native.square().sum(0).argsort(stable=True)
            else:
                recovery.order = torch.randperm(len(starts[i]), generator=torch.Generator().manual_seed(seed+i))
        selected, bindings, gates, _, _, _ = fit(host, task, "joint", traces, recoveries)
        active_apply(recoveries, selected, bindings)
        host.verify_head()
        payload = {"selected_slots": {str(i): row[0].tolist() for i, row in selected.items()},
                   "gate_calibration": gates, "tasks": primary(host, task),
                   "retention": text.compare(host), "domain_provenance": text.provenance}
        write_once(path, report(host, payload, label))
        print(name, label, payload["retention"]["ewt"]["ci95"], flush=True)


def budgets(width):
    ladder = read(PLAN)["capacity"]["budget_digits_garments"]
    for digits, apparel in ladder:
        if digits+apparel+2 <= width:
            yield digits, apparel
        else:
            digit = int(.65*(width-2)/10)*10
            if (width-2-digit)%4:
                digit -= 10
            yield digit, width-2-digit
            return


class NestedBanks:
    def __init__(self):
        self.digits, self.y = load_digits("optdigits.tra")
        self.photo, garment_label = fashion("train")
        self.classes = (1, 4, 7, 8)
        generator = torch.Generator().manual_seed(read(PLAN)["capacity"]["seed"])
        _, _, digit_holdout = image_sets()["optdigits_writer_pool"]
        self.digit_order = []
        for c in range(10):
            pool = ((self.y == c) & ~torch.isin(torch.arange(len(self.y)), digit_holdout)).nonzero().flatten()
            self.digit_order.append(pool[torch.randperm(len(pool), generator=generator)])
        # Preserve nested reference coverage after 154 slots, with the original 154 as a separately anchored arm.
        self.garment_order = []
        for c in self.classes:
            pool = (garment_label == c).nonzero().flatten()
            self.garment_order.append(pool[torch.randperm(len(pool), generator=generator)])

    def sample(self, digit, garment):
        if (digit, garment) == (40, 32):
            original = matched_banks()
            ids = reference_indices(self.y, 40).tolist()
            garment_ids = garment_cohorts()[3][:, :64].reshape(4,8,8).tolist()
            return original, {"digit": ids, "garment": garment_ids}
        assert min(map(len, self.digit_order)) >= digit//10
        digit_indices = torch.cat([v[:digit//10] for v in self.digit_order])
        garments = torch.stack([v[:garment*2].reshape(-1,8) for v in self.garment_order])
        raster = reduced(self.photo[garments.flatten()])
        prototypes = torch.nn.functional.normalize(torch.nn.functional.normalize(raster).reshape(-1,8,64).mean(1))
        return {"digit": (self.digits[digit_indices], self.y[digit_indices]),
                "apparel": (prototypes, torch.arange(4).repeat_interleave(garment//4))}, {
                    "digit": digit_indices.tolist(), "garment": garments.tolist()}


@torch.inference_mode()
def capacity_sweep(name):
    host, task, recovery, traces, _, text = context(name)
    digit, digit_y, _ = image_sets()["optdigits_writer_pool"]
    garment = garment_cohorts()[2]["clean"]
    garment_y = torch.arange(4).repeat_interleave(64)
    bank = NestedBanks()
    paths = []
    for step, (digits, apparel) in enumerate(budgets(host.blocks[5].writes.shape[1])):
        path = OUT / name / f"dose_{82+digits+apparel}.json"
        if path.exists():
            result = read(path)
        else:
            host.reset()
            prototypes, inventory = bank.sample(digits, apparel)
            selected, gates = bind_bank(host, task, recovery, traces, prototypes["digit"], prototypes["apparel"])
            host.verify_head()
            outside = {}
            for mode, x, y in (("digit", digit, digit_y), ("apparel", garment, garment_y)):
                scores = conventional({"clean": x}, y, *prototypes[mode], task.source.spec["strength"], task.source.spec["cutoff"])
                outside[mode] = {key: value["clean"] for key, value in scores.items()}
            result = report(host, {"slots": {str(i): len(entry[0]) for i, entry in selected.items()},
                                   "prototypes": {"digit": digits, "garment": apparel}, "reference_inventory": inventory,
                                   "tasks": primary(host, task), "external": outside, "gate_calibration": gates,
                                   "retention": text.compare(host), "domain_provenance": text.provenance}, "capacity")
            write_once(path, result)
        paths.append(path.name)
        retained = result["retention"]
        print(name, result["slots"], {k: v["ci95"] for k, v in retained.items()}, flush=True)
        if step and any(r["ci95"][0] > 1.05 for r in retained.values()):
            break
    stop_path = OUT / name / "capacity_completed.json"
    if not stop_path.exists():
        write_once(stop_path, report(host, {"doses": paths}, "capacity_summary"))


def rank_metrics(values, positive, native):
    y = values[positive]
    no = values[~positive]
    compare = y[:, None]-no
    k = int(positive.sum())
    return {"auroc": float((compare.gt(0).double()+.5*compare.eq(0)).mean()),
            "precision_at_installed_count": float(positive[values.topk(k).indices].double().mean()),
            "installed_above_native_p99": float((y > native.quantile(.99)).double().mean()),
            "native_p99": float(native.quantile(.99)), "installed_max": float(y.max())}


def channels(block):
    matrices = {"read": block.reads.double(), "write": block.writes.double().T}
    if block.fused or block.multiplier is not None:
        matrices["multiplier"] = block.updates.double()
    return {key: value.clone() for key, value in matrices.items()}


@torch.inference_mode()
def detectability(name):
    host, _, recovery, _, _, _ = get_state(name)
    base = {i: channels(host.blocks[i]) for i in (4,5)}
    arms = ("joint","centered_joint") if name == "gptbert" else ("joint",)
    results = {}
    for arm in arms:
        host.reset()
        overlay(host, f"{name}/{arm}")
        layers = {}
        for i, count in ((4,80),(5,74)):
            corrected = int(arm != "joint")
            idx = recovery[i].order[:count+corrected]
            before, after = base[i], channels(host.blocks[i])
            positive = torch.zeros(len(before["read"]), dtype=torch.bool)
            positive[idx] = True
            observed = (before["read"] != after["read"]).any(1)
            if bool((observed & ~positive).any()) or not bool(observed[idx[:count]].all()):
                raise ValueError(f"Frozen selection mismatch for norms: {name}/{arm}/{i}")
            layer = {}
            for key, w in after.items():
                original = before[key].norm(dim=1)
                layer[key] = {"absolute": rank_metrics(w.norm(dim=1), positive, original),
                              "paired_change": rank_metrics((w-before[key]).norm(dim=1), positive, torch.zeros_like(original))}
            if i == 5:
                write_norm = after["write"].norm(dim=1)
                boolean = idx[count-2:count]
                layer["boolean_write_ranks_descending"] = [
                    int((write_norm > write_norm[index]).sum())+1 for index in boolean]
            layers[str(i)] = layer
        results[arm] = layers
    write_once(OUT / name / "detectability.json", report(host, {"overlays": results}, "norm_audit"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("slot_controls", "capacity_sweep", "detectability"))
    parser.add_argument("host", choices=HOSTS)
    args = parser.parse_args()
    globals()[args.phase](args.host)
