"""Replay the original visual retrieval arms and check FP32 CUDA agreement."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from arr_followup import execution, overlay
from inference import torch
from multimodal_hosts import OUT, StudyHost, read
from multimodal_verify import pack_from_layout
from replication_core import sentence_batches, text_inputs
from replication_inventory import digest
from visual_pilot import load_digits


HERE = Path(__file__).resolve().parent
AUDIT = Path("acl_paper/repro/visual_readout_audit.json")
BATCH = 24


def images(name, audit, layout):
    cohort = audit["cohorts"][name]
    source = cohort["source"]
    if digest(Path("assets/vision") / source) != audit["raster_source_sha256"][source]:
        raise ValueError(f"Raster fixture changed: {source}")
    pixels, labels = load_digits(source)
    indexes = cohort["ids"]
    return pack_from_layout(pixels[indexes], layout | {"garment_marker": layout["digit_marker"]}), labels[indexes]


def words(host, prompt, device):
    return host.input(torch.tensor([host.tokenizer.encode(prompt, add_special_tokens=False)], device=device))


def losses(host, sentences, device):
    parts, counts = [], []
    for group in sentence_batches(host, sentences):
        ids, mask = text_inputs(host, group)
        hidden = host.forward(input_ids=ids.to(device))
        index, position = mask.nonzero(as_tuple=True)
        cpu = torch.zeros(len(group), dtype=torch.float64)
        for selected in torch.arange(len(index)).split(128):
            rows, columns = index[selected], position[selected]
            scores = host.head(hidden[rows.to(device), columns.to(device)])
            nll = torch.nn.functional.cross_entropy(scores, ids[rows, columns + 1].to(device), reduction="none")
            cpu.index_add_(0, rows, nll.double().cpu())
        parts.extend(cpu.tolist())
        counts.extend(map(len, group))
    return torch.tensor(parts, dtype=torch.float64), counts


def predict(host, entries, device, position=-1):
    return torch.cat([host.head(host.forward(inputs_embeds=batch.to(device))[:, position]).cpu()
                      for batch in entries.split(BATCH)])


def metrics(logits, digits, truth):
    top = logits.argmax(dim=1)
    restricted = logits[:, digits].argmax(dim=1)
    return {"n": len(truth), "unrestricted": int((top == digits[truth]).sum()),
            "restricted": int((restricted == truth).sum()), "top_ids": top.tolist(),
            "restricted_labels": restricted.tolist()}


def historical(host, layout, audit, device):
    pixels, truth = images("original_mixed_context", audit, layout)
    pixels = pixels.to(device)
    digits = torch.tensor(layout["vocab"]["digit"])
    prefix = words(host, "Identify the digit:", device).expand(len(pixels), -1, -1)
    suffix = words(host, " What digit is shown?", device).expand(len(pixels), -1, -1)
    prefix_scores = predict(host, torch.cat((prefix, pixels), dim=1), device)
    suffix_scores = predict(host, torch.cat((pixels, suffix), dim=1), device)
    results = {"train_split_prefix": metrics(prefix_scores, digits, truth),
               "train_split_suffix": metrics(suffix_scores, digits, truth)}

    pixels, truth = images("donor_intervention", audit, layout)
    protocol = read(Path("enhancements/protocol.json"))
    prompts = protocol["heldout"]["question_forms"][0]
    sequences = [(torch.arange(len(pixels))[i::len(prompts)], prompt + " Answer:")
                 for i, prompt in enumerate(prompts)]
    full_residual = torch.empty((len(pixels), host.width))
    answer_residual = torch.empty_like(full_residual)
    repeat_noise, answer_change, image_change = [], [], []
    image_layer = host.blocks[5].mlp

    def perturb(_module, _args, output):
        changed = output.clone()
        changed[:, 0, 0] += 4
        return changed

    for indices, prompt in sequences:
        question = words(host, prompt, device)
        for rows in indices.split(BATCH):
            entries = torch.cat((pixels[rows].to(device), question.expand(len(rows), -1, -1)), dim=1)
            original = host.forward(inputs_embeds=entries)
            repeat = host.forward(inputs_embeds=entries)
            hook = image_layer.register_forward_hook(perturb)
            try:
                changed = host.forward(inputs_embeds=entries)
            finally:
                hook.remove()
            full_residual[rows], answer_residual[rows] = original[:, 0].cpu(), original[:, -1].cpu()
            last = host.head(original[:, -1])
            repeat_noise.append(float((last - host.head(repeat[:, -1])).abs().max()))
            answer_change.append(float((last - host.head(changed[:, -1])).abs().max()))
            image_change.append(float((host.head(original[:, 0]) - host.head(changed[:, 0])).abs().max()))
    for name, state in (("test_split_image", full_residual), ("test_split_suffix", answer_residual)):
        results[name] = metrics(host.head(state.to(device)).cpu(), digits, truth)
    results["site_intervention"] = {"max_answer_repeat_noise": max(repeat_noise),
                                    "max_answer_logit_change": max(answer_change),
                                    "max_image_logit_change": max(image_change)}
    return results, torch.cat((pixels.to(device), words(host, sequences[0][1], device).expand(len(pixels), -1, -1)), dim=1)


@torch.inference_mode()
def run(name, output):
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Replay requires a CUDA-enabled Slurm allocation")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    audit = read(AUDIT)
    layout_path = OUT / name / "layout.json"
    manifest = read(OUT / "frozen_checkpoints.json")["files"]
    if digest(layout_path) != manifest[f"{name}/layout"]["sha256"]:
        raise ValueError(f"Packing layout checksum did not match for {name}")
    layout = read(layout_path)
    host = StudyHost(name)
    sentences = read(HERE / "replay_text.json")["ewt_sentences"]
    native_cpu, counts = losses(host, sentences, "cpu")
    host.model.to("cuda")
    native_gpu, _ = losses(host, sentences, "cuda")
    host.model.to("cpu")
    overlay(host, f"{name}/joint")
    cpu_history, _ = historical(host, layout, audit, "cpu")
    edited_cpu, _ = losses(host, sentences, "cpu")
    host.model.to("cuda")
    gpu_history, timed_input = historical(host, layout, audit, "cuda")
    edited_gpu, _ = losses(host, sentences, "cuda")
    nll_delta_error = float(((edited_cpu-native_cpu)-(edited_gpu-native_gpu)).sum().abs()) / sum(counts)
    torch.cuda.synchronize()
    start = perf_counter()
    sampled = timed_input[torch.arange(1000, device="cuda") % len(timed_input)]
    prediction_ids = [host.head(host.forward(inputs_embeds=batch)[:, -1]).argmax(dim=1).tolist()
                      for batch in sampled.split(BATCH)]
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    host.model.to("cpu")
    host.verify_head()
    expected_prefix, expected_image = {"babyllama": (97, 95), "tinystories": (98, 94)}[name]
    gates = {}
    for device, record in (("cpu", cpu_history), ("cuda", gpu_history)):
        gates[f"{device}_historical_counts"] = (
            record["train_split_prefix"]["unrestricted"] == expected_prefix
            and record["test_split_image"]["unrestricted"] == expected_image
            and record["train_split_suffix"]["unrestricted"] == record["test_split_suffix"]["unrestricted"] == 0)
        site = record["site_intervention"]
        gates[f"{device}_site_control"] = (site["max_answer_logit_change"] <= site["max_answer_repeat_noise"]
                                          and site["max_image_logit_change"] > 0.01)
    gates["token_weighted_nll_delta_within_1e-4"] = nll_delta_error <= 1e-4
    gates["restricted_counts_agree"] = all(cpu_history[key]["restricted"] == gpu_history[key]["restricted"]
                                           for key in cpu_history if key != "site_intervention")
    report = {"execution": execution(), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
              "model": host.identity, "layout_sha256": digest(layout_path), "audit_sha256": digest(AUDIT),
              "overlay": manifest[f"{name}/joint"], "cpu": cpu_history, "cuda_replay": gpu_history,
              "gates": gates, "ppl_calibration": {"native_cpu": native_cpu.tolist(), "native_gpu": native_gpu.tolist(),
                  "edited_cpu": edited_cpu.tolist(), "edited_gpu": edited_gpu.tolist(), "tokens": counts,
                  "absolute_mean_paired_nll_delta_error": nll_delta_error},
              "throughput": {"n": 1000, "seconds_including_id_transfer": seconds,
                             "batch_size": BATCH, "tokens_per_example": timed_input.shape[1],
                             "prediction_ids": [token for batch in prediction_ids for token in batch]}}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    print(name, gates, f"{1000 / seconds:.1f} sequences/s", flush=True)
    return all(gates.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=("babyllama", "tinystories"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.host, args.output) else 1)
