"""Fetch the public inputs pinned by the fixed-capacity validation protocols."""

from fetch_assets import BLIMP_REVISION, EWT_REVISION, fetch
from scope_pilot import hash_file
from validation_data import DATA, HASHES
from validation_extensions import CANONICAL_MNIST


def main():
    blimp = f"https://raw.githubusercontent.com/alexwarstadt/blimp/{BLIMP_REVISION}/data"
    ewt = f"https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/{EWT_REVISION}"
    mnist = "https://storage.googleapis.com/cvdf-datasets/mnist"
    urls = {
        "en_ewt-ud-dev.conllu": f"{ewt}/en_ewt-ud-dev.conllu",
        "intransitive.jsonl": f"{blimp}/intransitive.jsonl",
        "npi_present_1.jsonl": f"{blimp}/npi_present_1.jsonl",
        "piqa-valid-labels.lst": "https://yonatanbisk.com/piqa/data/valid-labels.lst",
        "piqa-valid.jsonl": "https://yonatanbisk.com/piqa/data/valid.jsonl",
        "usps.t.bz2": "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2",
        "lambada_test.jsonl": "https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl",
    }
    expected = HASHES | {"lambada_test.jsonl": "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226"}
    for name in CANONICAL_MNIST:
        path = f"mnist_canonical/{name}"
        urls[path] = f"{mnist}/{name}"
        expected[path] = CANONICAL_MNIST[name]
    for name, url in urls.items():
        _, item = fetch((f"validation/{name}", url))
        if item["sha256"] != expected[name]:
            raise ValueError(f"Hash mismatch for {name}")
    for name in CANONICAL_MNIST:
        historical = DATA / name
        if not historical.exists():
            payload = (DATA / "mnist_canonical" / name).read_bytes()
            if name == "train-images-idx3-ubyte.gz":
                # The original protocol hashed this partial transport file before discovering the issue.
                payload = payload[:5740348]
            historical.write_bytes(payload)
        if hash_file(historical) != HASHES[name]:
            raise ValueError(f"Historical transport record differs for {name}")


if __name__ == "__main__":
    main()
