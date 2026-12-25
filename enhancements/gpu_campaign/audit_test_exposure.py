"""Check whether any official OptDigits test rows remain historically unseen."""

import hashlib
import json
from pathlib import Path


def audit():
    source = Path("assets/vision/optdigits.tes")
    rasters = source.read_bytes()
    count = len(rasters.splitlines())
    cohorts = (
        ("results/vision/pilot.json", "official_test_indices"),
        ("results/interference/vision.json", "fresh_vision_indices"),
        ("results/fixed_capacity/vision.json", "optdigits_indices"),
    )
    covered, records = set(), []
    for filename, key in cohorts:
        record = Path(filename).read_bytes()
        rows = json.loads(record)[key]
        row_ids = set(rows)
        if len(row_ids) != len(rows) or any(not 0 <= row < count for row in row_ids):
            raise ValueError(f"Invalid unique source IDs in {filename}:{key}")
        records.append({"file": filename, "sha256": hashlib.sha256(record).hexdigest(), "key": key,
                        "rows": len(row_ids), "new_covered_rows": len(row_ids - covered)})
        covered.update(row_ids)
    return {"source": str(source.as_posix()), "sha256": hashlib.sha256(rasters).hexdigest(),
            "source_rows": count, "cohorts": records, "covered_rows": len(covered),
            "remaining_ids": sorted(set(range(count)) - covered)}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
