"""Compare stock and earlier installation on both prespecified development banks."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from arr_followup import execution
from autonomous_vision import pack_pixels
from geometric_vision import GeometricVision
from inference import torch
from multimodal_hosts import OUT, StudyHost, read
from multimodal_retention import document_ratio
from multimodal_study import trace
from replication_core import Port, Reconstruction, sentence_batches, text_nll
from replication_inventory import digest
from replication_study import active_apply, fit_bindings, pair_text, task_metrics
from validation_extensions import DotProduct
from visual_pilot import load_digits

from replay import metrics, predict, words


HERE = Path(__file__).parent
BLUEPRINT = Path("assets/replication/arr_followup/circuit_basis.pt")


def source_programs():
    src = torch.load(BLUEPRINT, map_location="cpu", weights_only=True)
    vision, dot = object.__new__(GeometricVision), object.__new__(DotProduct)
    vars(vision).update(src.pop("vision"))
    vars(dot).update(src.pop("dot"))
    return SimpleNamespace(**src, vision=vision, dot=dot)


def text_panels(host, panel):
    docs = {"gum": panel["gum"], "wiki": panel["wiki"]}
    texts = {"ewt": panel["ewt"], "domain": panel["domain"][host.name]}
    texts.update({name: [s for rows in groups.values() for s in rows] for name, groups in docs.items()})
    tokens = {name: sentence_batches(host, rows) for name, rows in texts.items()}
    baseline = {name: text_nll(host, batches) for name, batches in tokens.items()}

    def compare():
        result = {}
        for name, batches in tokens.items():
            before, counts = baseline[name]
            after, _ = text_nll(host, batches)
            value = (document_ratio(before, after, counts, docs[name]) if name in docs
                     else pair_text(after, before, counts))
            value.pop("nll_sum_by_sentence", None)
            result[name] = value
        return result

    return compare


def prepare(host, src, traces, layout, panel, places):
    early, late = places
    port = Port(host, src.basis, {i: traces[i] for i in places})
    marker, apparel_marker = src.vision.mode, src.basis[:, 8]

    def image(x, kind):
        return port.pack(pack_pixels(x, src.vision.pixels, kind))

    guard_dot = torch.rand((24, 6), generator=torch.Generator().manual_seed(16313), dtype=torch.float64) * 2 - 1
    digit = trace(host, packed=image(panel["digit_guards"], marker))
    apparel = trace(host, packed=image(panel["garment_guards"], apparel_marker))
    dot = trace(host, packed=port.pack(src.dot.pack(guard_dot)))
    combined = {i: tuple(torch.cat((a, b)) for a, b in zip(digit[i], apparel[i], strict=True)) for i in places}
    axes, _ = host.lexical(sum((layout[name] for name in ("digit", "apparel", "dot")), []))
    digit_axis, apparel_axis, boolean_axis = axes.split((10, 4, 2), dim=1)
    garment_types = torch.arange(4).repeat_interleave(8)
    geometry, garment = src.vision.programs(panel["garment_refs"], garment_types, src.spec)
    geometry = geometry | {"writes": geometry["writes"] @ port.map.T, "marker": marker + apparel_marker}
    garment = garment | {"writes": apparel_axis[:, garment_types].T * src.spec["gain"], "marker": apparel_marker}
    original_dot = src.dot_layers
    dot_program = {
        early: original_dot[4] | {"writes": original_dot[4]["writes"] @ port.map.T},
        late: original_dot[5] | {"writes": original_dot[5]["writes"] @ torch.linalg.pinv(torch.stack(src.directions)) @ boolean_axis.T},
    }
    recovered = {i: Reconstruction(host.blocks[i], traces[i][0]) for i in places}
    grouping = {early: ["visual", "dot"], late: ["digit", "apparel", "dot"]}
    programs = {"visual": {early: geometry}, "apparel": {late: garment}, "dot": dot_program}
    return port, image, digit_axis, recovered, grouping, programs, {"visual": combined, "digit": digit, "apparel": apparel, "dot": dot}


def timed_vocab_scores(host, pixels, labels, digits, protocol):
    delay_token = words(host, protocol["delay_token"], "cpu")
    if delay_token.shape[1] != 1:
        raise ValueError("The neutral continuation must tokenize to one token")
    reports = {}
    for prompt in protocol["prompts"]:
        text = words(host, prompt, "cpu").expand(len(labels), -1, -1)
        per_prompt = {}
        for length in protocol["delays"]:
            suffix = torch.cat((delay_token.expand(len(labels), length, -1), text), dim=1)
            variants = {"image": torch.cat((pixels, suffix), dim=1),
                        "shuffled": torch.cat((pixels.roll(len(labels) // 10, dims=0), suffix), dim=1),
                        "text_only": suffix}
            per_prompt[str(length)] = {key: metrics(predict(host, x, "cpu"), digits, labels)
                                        for key, x in variants.items()}
        reports[prompt] = per_prompt
    return reports


def rate(results, key):
    stats = [delay[key] for prompt in results.values() for delay in prompt.values()]
    return sum(block["unrestricted"] for block in stats) / sum(block["n"] for block in stats)


@torch.inference_mode()
def run(name, output):
    if not os.environ.get("SLURM_JOB_ID") or torch.get_num_threads() != 2:
        raise RuntimeError("The placement pilot must run with two threads under Slurm")
    protocol_path = HERE / "placement_protocol.json"
    protocol = read(protocol_path)
    panel = torch.load(HERE / "placement_inputs.pt", map_location="cpu", weights_only=True)
    cohort = panel["cohorts"]
    if cohort["protocol_sha256"] != digest(protocol_path):
        raise ValueError("The input manifest belongs to a different placement protocol")
    if digest(Path("assets/vision/optdigits.tra")) != cohort["optdigits_train_sha256"]:
        raise ValueError("Digit source hash changed")
    host = StudyHost(name)
    layout = read(OUT / name / "layout.json")["vocab"]
    traces = trace(host, sentence_batches(host, panel["calibration"]))
    compare = text_panels(host, panel)
    src = source_programs()
    pixels, labels = load_digits("optdigits.tra")
    pilot_rows = cohort["digit_roles"]["pilot"]
    pilot_x, pilot_y = pixels[pilot_rows], labels[pilot_rows]
    dot_values = torch.rand((240, 6), generator=torch.Generator().manual_seed(16309), dtype=torch.float64) * 2 - 1
    dot_truth = ((dot_values[:, :3] * dot_values[:, 3:]).sum(dim=1) > 0).long()
    signatures = {}
    for arm, places in protocol["placements"].items():
        host.reset()
        early, late = places
        port, image, axis, recovery, grouping, programs, guards = prepare(host, src, traces, layout, panel, places)
        signatures[arm] = {}
        for bank, rows in cohort["digit_banks"].items():
            host.reset()
            bank_y = labels[rows]
            _, digit = src.vision.programs(pixels[rows], bank_y, src.spec)
            digit = digit | {"writes": axis[:, bank_y].T * src.spec["gain"]}
            fits, bindings, gates, seconds = fit_bindings(host, port, programs | {"digit": {late: digit}},
                                                         grouping, traces, guards, recovery)
            slots = [len(fits[i][0]) for i in places]
            if slots != protocol["slot_budgets"]:
                raise ArithmeticError(f"Expected fixed budgets, got {slots}")
            active_apply(recovery, fits, bindings)
            host.verify_head()
            packed = image(pilot_x, src.vision.mode)
            matched = timed_vocab_scores(host, packed, pilot_y, torch.tensor(layout["digit"]), protocol)
            local = {"digit": task_metrics(host, packed, pilot_y, layout["digit"]),
                     "apparel": task_metrics(host, image(panel["garment_test"], src.basis[:, 8]),
                                             torch.arange(4).repeat_interleave(64), layout["apparel"]),
                     "dot": task_metrics(host, port.pack(src.dot.pack(dot_values)), dot_truth, layout["dot"])}
            signatures[arm][bank] = {"layers": [host.layer_indices[i] for i in places], "gates": gates,
                                     "slot_indices": [fits[i][0].tolist() for i in places], "fit_seconds": seconds,
                                     "local": local, "retention": compare(), "suffix": matched,
                                     "rates": {key: rate(matched, key) for key in ("image", "shuffled", "text_only")}}
            print(name, arm, bank, signatures[arm][bank]["rates"], flush=True)

    threshold = protocol["pilot_point_thresholds"]
    screen = {}
    for bank in cohort["digit_banks"]:
        current = signatures["one_block_earlier"][bank]
        baseline = signatures["stock_position"][bank]
        rates = current["rates"]
        screen[bank] = {
            "minimum_suffix_accuracy": rates["image"] >= threshold["minimum_suffix_accuracy"],
            "gain_vs_shuffled": rates["image"] - rates["shuffled"] >= threshold["minimum_gain_vs_shuffled"],
            "gain_vs_stock": rates["image"] - baseline["rates"]["image"] >= threshold["minimum_gain_vs_stock_position"],
            "preserved_local": all((count["greedy"]["correct"] - baseline["local"][key]["greedy"]["correct"])
                                   / count["greedy"]["n"] >= -threshold["maximum_local_accuracy_loss"]
                                   for key, count in current["local"].items()),
            "development_retention": all(r["ppl_ratio"] <= threshold["maximum_ppl_ratio"]
                                         for r in current["retention"].values()),
        }
    report = {"host": name, "execution": execution(), "cohort_sha256": digest(HERE / "placement_cohorts.json"),
              "protocol_sha256": digest(protocol_path), "screen": screen, "results": signatures,
              "placement_screen_passed": all(all(bank.values()) for bank in screen.values())}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=("babyllama", "tinystories"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.host, args.output)
