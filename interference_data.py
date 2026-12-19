"""Fresh, disjoint cohorts for the fixed-capacity retention experiment."""

import random

from fetch_assets import ASSETS
from scope_data import Query


def text_splits():
    def sentences(path):
        return [line[9:] for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("# text = ")]

    train = sentences(ASSETS / "scope/en_ewt-ud-train.conllu")
    test = sentences(ASSETS / "retention/en_ewt-ud-test.conllu")
    previous_agreement = {i * len(test) // 120 for i in range(120)}
    remaining = [i for i in range(len(test)) if i not in previous_agreement]
    previous_scope = set(random.Random(861).sample(remaining, 120))
    fresh = random.Random(74108).sample([i for i in remaining if i not in previous_scope], 300)
    calibration = random.Random(74109).sample(range(len(train)), 192)
    return {"carrier": [train[i] for i in calibration[:96]], "development": [train[i] for i in calibration[96:]],
            "test": [test[i] for i in fresh], "test_indices": fresh, "train_indices": calibration}


def scope_splits():
    descriptions = ("The ceramic flask was left beside the cabinet", "The dunes shaded the eastern route at sunrise",
                    "The repair log was stored in a brass drawer", "A young astronomer prepared a new mirror",
                    "Two interpreters compared the official transcript", "A brief discussion took place before the vote",
                    "A carpenter measured a spare window frame", "The keeper recounted the incident after supper",
                    "A folded notice fell out of the envelope", "The library admitted several late visitors",
                    "The map labels were printed on heavy cloth", "Several villagers watched the distant smoke")

    def create(names, depths, split):
        rows = []
        for i, header in enumerate(names):
            for depth in depths:
                for atom in (0, 1):
                    for outside_count in (1, 2):
                        word = ("True", "False")[atom]
                        event = "It is not the case that " if i % 2 else "not "
                        expression = (event * depth) + word
                        out = f"{header}. An older entry had {'not ' * outside_count}True."
                        rows.append(Query(out, expression, (depth + atom) % 2 == 0,
                                          f"{split}:{i}:{depth}", depth, outside_count, atom))
        return rows

    return {"carrier": create(descriptions[:3], (1, 2, 4, 5), "carrier"),
            "development": create(descriptions[3:6], (1, 3, 4, 6), "dev"),
            "test": create(descriptions[6:], (0, 2, 4, 5, 7, 9, 10, 11), "test")}
