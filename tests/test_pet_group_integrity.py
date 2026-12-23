"""PET-grouped data leakage and partition integrity validation tests."""
import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "nlptrio_results"


def test_no_pet_leakage_within_any_fold():
    parts = pd.read_csv(RESULTS / "frozen_fold_partitions.csv")
    audit = json.loads((RESULTS / "audit.json").read_text(encoding="utf-8"))

    assert audit["total_rows"] == 2436
    assert audit["num_pets"] == 70
    assert audit["duplicate_ids"] == 0

    all_test_rows = []
    all_test_pets = []
    for fold, grp in parts.groupby("fold"):
        tr = set(grp.loc[grp["partition"] == "train", "PET"])
        va = set(grp.loc[grp["partition"] == "dev", "PET"])
        te = set(grp.loc[grp["partition"] == "test", "PET"])
        assert tr.isdisjoint(va), f"Fold {fold}: train/dev PET overlap: {tr & va}"
        assert tr.isdisjoint(te), f"Fold {fold}: train/test PET overlap: {tr & te}"
        assert va.isdisjoint(te), f"Fold {fold}: dev/test PET overlap: {va & te}"
        assert len(tr | va | te) == 70, f"Fold {fold}: missing PET groups"
        all_test_rows.extend(grp.loc[grp["partition"] == "test", "row_index"].tolist())
        all_test_pets.extend(list(te))

    assert len(all_test_rows) == 2436 and len(set(all_test_rows)) == 2436, "Every row must be tested exactly once OOF"
    assert len(all_test_pets) == 70 and len(set(all_test_pets)) == 70, "Every PET group must be tested exactly once OOF"


if __name__ == "__main__":
    test_no_pet_leakage_within_any_fold()
    print("PASS: zero PET leakage across all 5 frozen folds; full OOF coverage verified.")
