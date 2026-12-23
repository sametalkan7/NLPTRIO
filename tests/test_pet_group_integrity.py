import json
import unittest
from pathlib import Path

import pandas as pd


RESULTS = Path(__file__).resolve().parents[1] / "nlptrio_results"


class PetGroupIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.partitions = pd.read_csv(RESULTS / "frozen_fold_partitions.csv")
        cls.audit = json.loads(
            (RESULTS / "audit.json").read_text(encoding="utf-8")
        )

    def test_each_fold_is_a_complete_disjoint_row_partition(self):
        self.assertEqual(set(self.partitions["fold"]), set(range(5)))
        self.assertEqual(
            set(self.partitions["partition"]), {"train", "dev", "test"}
        )

        all_rows = set(range(self.audit["total_rows"]))
        for fold, frame in self.partitions.groupby("fold"):
            with self.subTest(fold=fold):
                row_sets = {
                    name: set(part["row_index"])
                    for name, part in frame.groupby("partition")
                }
                self.assertEqual(
                    row_sets["train"] | row_sets["dev"] | row_sets["test"],
                    all_rows,
                )
                self.assertTrue(row_sets["train"].isdisjoint(row_sets["dev"]))
                self.assertTrue(row_sets["train"].isdisjoint(row_sets["test"]))
                self.assertTrue(row_sets["dev"].isdisjoint(row_sets["test"]))

    def test_pet_groups_do_not_leak_between_partitions(self):
        for fold, frame in self.partitions.groupby("fold"):
            with self.subTest(fold=fold):
                pet_sets = {
                    name: set(part["PET"])
                    for name, part in frame.groupby("partition")
                }
                self.assertTrue(pet_sets["train"].isdisjoint(pet_sets["dev"]))
                self.assertTrue(pet_sets["train"].isdisjoint(pet_sets["test"]))
                self.assertTrue(pet_sets["dev"].isdisjoint(pet_sets["test"]))
                self.assertEqual(
                    len(pet_sets["train"] | pet_sets["dev"] | pet_sets["test"]),
                    self.audit["num_pets"],
                )

    def test_each_row_and_pet_is_held_out_exactly_once(self):
        held_out = self.partitions.loc[
            self.partitions["partition"].eq("test")
        ]
        self.assertEqual(len(held_out), self.audit["total_rows"])
        self.assertEqual(held_out["row_index"].nunique(), self.audit["total_rows"])
        self.assertEqual(held_out["PET"].nunique(), self.audit["num_pets"])
        self.assertTrue(held_out["row_index"].value_counts().eq(1).all())
        self.assertTrue(held_out.groupby("PET")["fold"].nunique().eq(1).all())

    def test_frozen_partition_sizes_match_audit(self):
        partition_name = {"train": "train", "val": "dev", "test": "test"}

        for recorded_fold in self.audit["folds"]:
            fold = recorded_fold["fold"]
            for audit_name, csv_name in partition_name.items():
                with self.subTest(fold=fold, partition=audit_name):
                    frame = self.partitions.loc[
                        self.partitions["fold"].eq(fold)
                        & self.partitions["partition"].eq(csv_name)
                    ]
                    recorded = recorded_fold[audit_name]
                    self.assertEqual(len(frame), recorded["sentences"])
                    self.assertEqual(frame["PET"].nunique(), recorded["pets"])


if __name__ == "__main__":
    unittest.main()
