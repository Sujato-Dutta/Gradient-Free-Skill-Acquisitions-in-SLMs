"""Lock fresh prompt and image manifests before any probe or edit scoring."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from capacity_pilot import mnist
from inference import torch
from multimodal_robustness import study_cohorts
from replication_data import image_sets
from validation_data import digit_cohorts, mnist_source, reduced
from validation_tangent import remaining_digits
from visual_pilot import sample


HERE = Path(__file__).parent
CAMPAIGN = Path("enhancements/gpu_campaign")


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def raster_key(image):
    return (image * 16).round().to(torch.uint8).numpy().tobytes()


def freeze():
    spec = read(HERE / "protocol.json")
    prompts = read(HERE / "prompt_catalog.json")
    prior = read(CAMPAIGN / "confirmation_cohorts.json")
    placement = read(CAMPAIGN / "placement_cohorts.json")
    train_path = Path("assets/vision/optdigits.tra")
    test_path = Path("assets/vision/optdigits.tes")
    source_path = Path("assets/replication/arr_followup/tinystories_valid.txt")
    train, test = ([bytes(map(int, r.split(b","))) for r in path.read_bytes().splitlines()]
                   for path in (train_path, test_path))
    banned = {r[:-1] for r in test}
    banned.update(train[i][:-1] for i in prior["excluded_train_ids"])
    banned.update(train[int(i)][:-1] for i in prior["raster_sha256"])
    eligible = []
    opt_seen = set(banned)
    for i, r in enumerate(train):
        if r[:-1] not in opt_seen:
            opt_seen.add(r[:-1])
            eligible.append({"id": i, "label": r[-1], "raster_sha256": sha(r[:-1])})
    # The prior registered study exhausted digit 6. Preserve every remaining
    # OptDigits raster and report class support. Use the separate MNIST panel
    # for a class-balanced, cross-source comparison.
    e5 = spec["E5"]
    original = read(Path("results/validation/predicate_followup.json"))
    mnist_pixels, labels = mnist_source()
    overlap = read(Path("results/multimodal/robustness/digit_overlap.json"))
    # Exclude the complete reproducible historical MNIST cohorts and gate rows.
    # Also exclude colliding reduced rasters, including all OptDigits rows.
    forecast = read(Path("results/validation/forecast.json"))["cohorts"]["vision_ids"]["mnist"]
    tangent = read(Path("results/validation/tangent_forecast.json"))["holdout"]["mnist_new"]
    guards = mnist(40)[2].tolist() + forecast + tangent + original["image_ids"]
    gates = sample(labels, 10, 67719, torch.tensor(guards)).tolist()
    seen = set(gates + original["image_ids"])
    for cohort in (mnist(40), digit_cohorts()["mnist"], remaining_digits()["mnist_new"],
                   image_sets()["mnist"], study_cohorts()["digit"]):
        seen.update(cohort[2].tolist())
    seen.update(row[1] for row in overlap["overlap"])
    reduced_images = reduced(mnist_pixels)
    raw_keys = [raster_key(img) for img in reduced_images]
    blocked = {raw_keys[i] for i in seen} | {r[:-1] for r in train + test}
    rng = random.Random(e5["image_seed"])
    mnist_panels = {}
    for name in ("E5", "E2", "E4"):
        panel = []
        for label in range(10):
            order = (labels == label).nonzero().flatten().tolist()
            rng.shuffle(order)
            ok = 0
            for i in order:
                if raw_keys[i] not in blocked:
                    blocked.add(raw_keys[i])
                    panel.append({"id": i, "label": label, "raster_sha256": sha(raw_keys[i]),
                                  "packed_source_sha256": sha(reduced_images[i].contiguous().numpy().tobytes())})
                    ok += 1
                    if ok == e5["images_per_digit"]:
                        break
            if ok != e5["images_per_digit"]:
                raise ValueError("Insufficient previously unused MNIST rasters")
        mnist_panels[name] = panel
    story = read(CAMPAIGN / "confirmation_story_panel.json")
    used = set(story["ids"]) | set(placement["domain_ids"]["tinystories"])
    population = {}
    for i, text in enumerate(t for t in source_path.read_text(encoding="utf-8").split("<|endoftext|>") if t.strip()):
        words = text.split()
        if i not in used and 30 <= len(words) <= 360:
            prefix = " ".join(words[:24])
            tail = " " + " ".join(words[24:30])
            population.setdefault(prefix, (i, tail))
    rng = random.Random(e5["story_seed"])
    stories = rng.sample(list(population.items()), e5["counts"]["story"])
    categories = {k: ([{"prompt": p, "continuation": ""} for p in v] if k in ("direct", "indirect")
                      else [{"prompt": p, "continuation": tail} for p, tail in v])
                  for k, v in prompts.items() if k not in ("E3_fit", "E3_evaluation")}
    categories["story"] = [{"prompt": prefix, "continuation": tail, "source_row": i}
                           for prefix, (i, tail) in stories]
    if {k: len(v) for k, v in categories.items()} != e5["counts"]:
        raise ValueError("Prompt counts differ from protocol")
    all_prompts = [r["prompt"] for entries in categories.values() for r in entries]
    probe_prompts = [r[1] for role in ("E3_fit", "E3_evaluation") for r in prompts[role]]
    historical = read(CAMPAIGN / "f5_routing_protocol.json")
    old = set(historical["fit"]["identity"] + historical["fit"]["unrelated"]
              + historical["holdout"]["identity"] + historical["holdout"]["unrelated"])
    if len(set(all_prompts + probe_prompts)) != len(all_prompts + probe_prompts) or old.intersection(all_prompts + probe_prompts):
        raise ValueError("A prompt was duplicated or reused from F5")
    source_files = [HERE / name for name in ("protocol.json", "prompt_catalog.json")]
    source_files += [train_path, test_path, source_path, CAMPAIGN / "confirmation_cohorts.json",
                     CAMPAIGN / "placement_cohorts.json", CAMPAIGN / "confirmation_story_panel.json",
                     *sorted(Path("assets/vision/mnist").glob("t10k-*.gz"))]
    return {"hashes": {x.resolve().relative_to(Path.cwd()).as_posix(): sha(x.read_bytes()) for x in source_files},
            "prompts": categories, "probes": {k: prompts[k] for k in ("E3_fit", "E3_evaluation")},
            "E5_optdigits": eligible, "E5_optdigits_support": dict(sorted(Counter(r["label"] for r in eligible).items())),
            "MNIST": mnist_panels, "MNIST_historical_excluded_ids": sorted(seen),
            "interpretation": "All remaining OptDigits images with the archived exact-raster exclusions. No OptDigits rows remain for digit 6. MNIST is an independently hash-disjoint cross-source panel, with additional distinct reservations for E2 or E4 if reached."}


if __name__ == "__main__":
    d = freeze()
    output = HERE / "locked_inputs.json"
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(d, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    with output.with_suffix(".sha256").open("x", encoding="ascii", newline="\n") as handle:
        handle.write(f"{sha(output.read_bytes())}  {output.name}\n")
    print("Locked", {k: len(v) for k, v in d["prompts"].items()}, "on", len(d["E5_optdigits"]),
          "OptDigits and", len(d["MNIST"]["E5"]), "MNIST rasters.", flush=True)
