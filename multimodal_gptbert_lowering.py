"""A mean-cancelling port for the released GPT-BERT post-GeGLU LayerNorm."""

import argparse
import hashlib
from pathlib import Path

from inference import CPU_IDS, torch

from multimodal_data import fashion, garment_cohorts, retention_data
from multimodal_hosts import OUT, StudyHost, generation_audit, read
from multimodal_retention import cohort as gum_cohort, document_ratio, PROTOCOL as GUM_PROTOCOL
from multimodal_study import Experiments, fit, trace
from multimodal_verify import apply_overlay
from pilot import write
from replication_core import Reconstruction, sentence_batches, text_inputs, text_nll
from replication_export import changed_tensors, save_overlay
from replication_inventory import digest
from replication_study import active_apply, task_metrics
from validation_data import reduced


FOLDER = OUT / "gptbert"
PROTOCOL = FOLDER / "centered_lowering_protocol.json"


def new_apparel():
    _, _, _, _, old_test_ids = garment_cohorts()
    data, labels = fashion("t10k")
    seed = torch.Generator().manual_seed(16343)
    eligible = torch.ones(len(labels), dtype=torch.bool)
    eligible[old_test_ids.flatten()] = False
    blocks = []
    for label in labels[old_test_ids[:, 0]]:
        ids = ((labels == label) & eligible).nonzero().flatten()
        blocks.append(ids[torch.randperm(len(ids), generator=seed)[:64]])
    ids = torch.cat(blocks)
    return reduced(data[ids]), torch.arange(4).repeat_interleave(64), ids


def protocol():
    _, _, ids = new_apparel()
    return {"model": "gptbert", "cpu_ids": CPU_IDS, "fashion_test_ids": ids.tolist(),
            "code_sha256": digest(Path(__file__)), "gum_protocol_sha256": digest(GUM_PROTOCOL),
            "earlier_checkpoint_sha256": read(FOLDER / "joint.json")["overlay"]["sha256"],
            "text_ids": hashlib.sha256("\n".join(sum(gum_cohort().values(), [])).encode()).hexdigest(),
            "rule": "one zero-activation, negative-sum write channel per edited MLP; cap the p99 installed activation L2 norm at 2% of the native norm scale on the protected probe"}


def native_sigmas(host, encoded):
    values = {4: [], 5: []}
    handles, mask = [], None

    def measure(layer):
        def hook(_module, args):
            variance = args[0].transpose(0, 1)[mask].double().var(dim=-1, correction=0)
            values[layer].append(variance.sqrt())
        return hook

    for i in values:
        norm = host.blocks[i].mlp.mlp[3]
        handles.append(norm.register_forward_pre_hook(measure(i)))
    try:
        for batch in encoded:
            ids, mask = text_inputs(host, batch)
            host.forward(input_ids=ids)
    finally:
        for handle in handles:
            handle.remove()
    return {i: float(torch.cat(result).median().clamp_min(1e-8)) for i, result in values.items()}


def centered_fit(host, task, calibration, rebuild, train):
    old, compiled, _, _, _, grouping = fit(host, task, "joint", calibration, rebuild)
    native_scale = native_sigmas(host, sentence_batches(host, train[:16]))
    fit_with_guard, lowered, diagnostic = {}, {}, {}
    for layer, bindings in compiled.items():
        probe = torch.cat([calibration[layer][1]] + [part[layer][1] for part in task.protect.values()])
        activities = []
        for readout, _, _, multiplier in bindings:
            gate = torch.nn.functional.gelu(probe @ readout.T, approximate="tanh")
            activities.append(gate * (probe @ multiplier.T))
        norm = torch.cat(activities, dim=1).norm(dim=1)
        budget = 0.02 * native_scale[layer] * len(rebuild[layer].order) ** 0.5
        high = float(torch.quantile(norm, 0.99))
        shrink = min(1.0, budget / max(high, 1e-12))
        lowered[layer] = [(gate, bias, writes * (native_scale[layer] / shrink), multiplier * shrink)
                          for gate, bias, writes, multiplier in bindings]
        guard_write = -torch.cat([item[2] for item in lowered[layer]], dim=1).sum(dim=1, keepdim=True)
        zero = torch.zeros((1, host.width), dtype=torch.float64)
        lowered[layer].append((zero, torch.zeros(1, dtype=torch.float64), guard_write, zero))
        fit_with_guard[layer] = rebuild[layer].fit(len(old[layer][0]) + 1)
        diagnostic[str(layer)] = {"native_post_gate_std": native_scale[layer], "probe_activity_p99": high,
                                  "up_multiplier_scale": shrink, "guard_slots": 1}
    return fit_with_guard, lowered, grouping, diagnostic


@torch.inference_mode()
def run():
    if (FOLDER / "centered_lowering.json").exists():
        return
    host = StudyHost("gptbert")
    train, _, _ = retention_data()
    calibration = trace(host, sentence_batches(host, train))
    task = Experiments(host, calibration, garment_cohorts())
    rebuild = {i: Reconstruction(host.blocks[i], where[0]) for i, where in calibration.items()}
    packed, labels, _ = new_apparel()
    packed = task.pack_visual(packed, task.garment_marker)
    gum = gum_cohort()
    evaluation = sentence_batches(host, sum(gum.values(), []))
    native, counts = text_nll(host, evaluation)
    native_apparel = task_metrics(host, packed, labels, task.vocab["apparel"])
    old = read(FOLDER / "joint.json")["overlay"]
    if digest(Path(old["path"])) != old["sha256"]:
        raise ValueError("Earlier GPT-BERT overlay differs from its archive")
    apply_overlay(host, Path(old["path"]))
    old_apparel = task_metrics(host, packed, labels, task.vocab["apparel"])
    host.reset()
    chosen, lowered, grouping, diagnostic = centered_fit(host, task, calibration, rebuild, train)
    active_apply(rebuild, chosen, lowered)
    for i, plan in chosen.items():
        indices = plan[0]
        columns = host.blocks[i].writes
        columns[:, indices[-1]] = -columns[:, indices[:-1]].double().sum(dim=1).float()
        diagnostic[str(i)]["zero_sum_max_float_residual"] = float(columns[:, indices].double().sum(dim=1).abs().max())
    host.verify_head()
    score = task_metrics(host, packed, labels, task.vocab["apparel"])
    active, _ = text_nll(host, evaluation)
    generation = generation_audit(host.model, host.tokenizer)
    overlay = save_overlay(FOLDER / "centered_joint_overlay.safetensors", changed_tensors(host))
    digit_and_dot = task.score(("digit", "dot"))
    modes = grouping[5]
    start = sum(len(lowered[5][i][0]) for i in range(modes.index("apparel")))
    length = len(lowered[5][modes.index("apparel")][0])
    heads = chosen[5][0]
    down = host.blocks[5].writes
    targets, guard = heads[start:start + length], heads[-1]
    down[:, guard] += down[:, targets].sum(dim=1)
    down[:, targets] = 0
    knockout = task_metrics(host, packed, labels, task.vocab["apparel"])
    host.reset()
    if digest(Path(overlay["path"])) != overlay["sha256"]:
        raise ValueError("Centered checkpoint failed the saved digest check")
    apply_overlay(host, Path(overlay["path"]))
    replay = task_metrics(host, packed[:12], labels[:12], task.vocab["apparel"])
    if any(replay[key]["per_item"] != score[key]["per_item"][:12] for key in replay):
        raise ValueError("Centered checkpoint predictions changed after reload")
    write(FOLDER / "centered_lowering.json", {"protocol_sha256": digest(PROTOCOL), "diagnostic": diagnostic,
          "slots": {str(i): len(value[0]) for i, value in chosen.items()}, "overlay": overlay,
          "native_apparel": native_apparel, "original_lowering_apparel": old_apparel, "centered_apparel": score,
          "apparel_vote_knockout": knockout, "other_installed_tasks": digit_and_dot,
          "gum_ppl": document_ratio(native, active, counts, gum), "generation": generation, "reload_verified": True})
    print("GPT-BERT centered lowering", score["greedy"]["correct"], "of", len(labels),
          "GUM PPL", float(((active - native).sum() / counts.sum()).exp()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    args = parser.parse_args()
    config = protocol()
    if args.stage == "plan":
        if PROTOCOL.exists():
            raise FileExistsError(PROTOCOL)
        write(PROTOCOL, config)
        print("Frozen centered GPT-BERT lowering", digest(PROTOCOL), flush=True)
    else:
        if read(PROTOCOL) != config or torch.get_num_threads() != 2:
            raise ValueError("Centered lowering protocol drift")
        run()
