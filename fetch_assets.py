"""Download pretrained weights and benchmark data at immutable revisions."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


ASSETS = Path(__file__).resolve().parent / "assets"
MODEL_REVISION = "cf967c0a9a04383db6f7b1108d86b2962634b4ac"
BLIMP_REVISION = "3e56b06fcabca9b30822fc66435fca6b1aa40bb1"
SYNTAXGYM_REVISION = "43f1f86b746254406dafc89bd17b9d4976607ef6"
EWT_REVISION = "491be069d36e378f67c29f183699eea88308ea42"
AGREEMENT_REVISION = "dbffbf0f2ef86c50bac204d7a2292862e1c6036f"
BLIMP = (
    "distractor_agreement_relational_noun",
    "distractor_agreement_relative_clause",
    "regular_plural_subject_verb_agreement_1",
    "irregular_plural_subject_verb_agreement_1",
    "anaphor_number_agreement",
    "wh_island",
)
SYNTAXGYM = ("number_prep", "number_orc", "number_src")


def fetch(entry):
    target, url = entry
    path = ASSETS / target
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        request = Request(url, headers={"User-Agent": "pythia-agreement-pilot/1.0"})
        with urlopen(request, timeout=120) as response:
            data = response.read()
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(path)
    with path.open("rb") as stream:
        metadata = {"url": url, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    print(target, metadata["sha256"], flush=True)
    return target, metadata


def main():
    model_url = f"https://huggingface.co/EleutherAI/pythia-14m/resolve/{MODEL_REVISION}"
    entries = [(f"model/{name}", f"{model_url}/{name}") for name in (
        "config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors",
    )]
    blimp_url = f"https://raw.githubusercontent.com/alexwarstadt/blimp/{BLIMP_REVISION}/data"
    entries.extend((f"blimp/{name}.jsonl", f"{blimp_url}/{name}.jsonl") for name in BLIMP)
    syntax_url = (
        "https://raw.githubusercontent.com/cpllab/syntactic-generalization/"
        f"{SYNTAXGYM_REVISION}/test_suites/json"
    )
    entries.extend((f"syntaxgym/{name}.json", f"{syntax_url}/{name}.json") for name in SYNTAXGYM)
    ewt_url = f"https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/{EWT_REVISION}"
    entries.append(("retention/en_ewt-ud-test.conllu", f"{ewt_url}/en_ewt-ud-test.conllu"))
    agreement_url = f"https://raw.githubusercontent.com/facebookresearch/colorlessgreenRNNs/{AGREEMENT_REVISION}/data"
    entries.append(("gulordava/generated.tab", f"{agreement_url}/agreement/English/generated.tab"))
    entries.extend((f"linzen/subj_agr_filtered.{extension}", f"{agreement_url}/linzen_testset/subj_agr_filtered.{extension}")
                   for extension in ("gold", "text"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        manifest = dict(pool.map(fetch, entries))
    (ASSETS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
