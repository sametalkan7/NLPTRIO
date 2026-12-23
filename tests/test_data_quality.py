import tempfile
import unittest
from pathlib import Path

import pandas as pd

from NLPTRIO_data_quality import (
    build_audit,
    duplicate_groups,
    normalize_text,
    normalized_masked_context,
    normalized_original,
    save_audit,
)


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "nlptrio_results" / "baseline_predictions.csv"
PARTITIONS = ROOT / "nlptrio_results" / "frozen_fold_partitions.csv"


class DataQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = build_audit(PREDICTIONS, PARTITIONS)

    def test_committed_dataset_passes_hard_leakage_checks(self):
        summary = self.audit["summary"]
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["n_rows"], 2436)
        self.assertEqual(summary["n_pets"], 70)
        self.assertEqual(summary["duplicate_source_ids"], 0)
        self.assertEqual(summary["exact_duplicate_groups"], 0)
        self.assertEqual(summary["masked_context_duplicate_groups"], 0)
        self.assertEqual(summary["partition_overlap_total"], 0)
        self.assertEqual(summary["status"], "pass_with_warnings")

    def test_all_partition_pairs_are_overlap_free(self):
        overlaps = self.audit["partition_overlap"]
        self.assertEqual(len(overlaps), 15)
        self.assertEqual(set(overlaps["fold"]), set(range(5)))
        for column in (
            "row_overlap",
            "pet_overlap",
            "normalized_text_overlap",
            "masked_context_overlap",
        ):
            with self.subTest(column=column):
                self.assertTrue(overlaps[column].eq(0).all())

    def test_pet_metadata_records_ambiguity_and_topic_warning(self):
        summary = self.audit["summary"]
        self.assertEqual(summary["label_ambiguous_pets"], 56)
        self.assertEqual(summary["single_label_pets"], 14)
        self.assertEqual(summary["multiple_topic_pets"], 1)
        self.assertEqual(summary["multiple_topic_pet_names"], ["göğüs"])

        chest = self.audit["pet_metadata"].set_index("PET").loc["göğüs"]
        self.assertEqual(chest["n_categories"], 2)
        self.assertEqual(
            chest["categories"],
            "bodily functions | physical/mental attributes",
        )

    def test_heuristic_flags_two_cross_pet_test_boundary_pairs(self):
        pairs = self.audit["near_duplicates"]
        summary = self.audit["summary"]
        self.assertEqual(len(pairs), 2)
        self.assertEqual(summary["cross_pet_near_duplicate_pairs"], 2)
        self.assertEqual(summary["near_duplicate_pairs_crossing_test_boundary"], 2)
        self.assertEqual(summary["near_duplicate_test_boundary_fold_instances"], 4)
        self.assertEqual(
            set(map(tuple, pairs[["left_row_index", "right_row_index"]].to_numpy())),
            {(1679, 1993), (1781, 1810)},
        )
        self.assertTrue(pairs["masked_context_similarity"].between(0.87, 0.89).all())
        self.assertTrue(pairs["test_boundary_folds"].str.contains("2:").all())
        self.assertTrue(pairs["test_boundary_folds"].str.contains("3:").all())

    def test_unicode_whitespace_and_marker_normalization(self):
        self.assertEqual(normalize_text("  ＡBC\n DEF  "), "abc def")
        marked = "Önce [PET_BOUNDARY]Hedef İfade[PET_BOUNDARY] sonra"
        self.assertEqual(normalized_original(marked), "önce hedef ifade sonra")
        self.assertEqual(normalized_masked_context(marked), "önce [mask] sonra")
        for invalid in ("işaretsiz", f"{marked} ve {marked}"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                normalized_original(invalid)

    def test_duplicate_detector_distinguishes_text_and_context(self):
        frame = pd.DataFrame(
            {
                "ROW_INDEX": [0, 1, 2],
                "ID": [1, 2, 3],
                "PET": ["hedef", "hedef", "başka"],
                "normalized_text": ["aynı hedef", "aynı hedef", "aynı başka"],
                "normalized_masked_context": ["aynı [mask]"] * 3,
            }
        )
        duplicates = duplicate_groups(frame)
        full = duplicates.loc[duplicates["kind"].eq("normalized_full_text")]
        contexts = duplicates.loc[
            duplicates["kind"].eq("normalized_masked_context")
        ]
        self.assertEqual(len(full), 1)
        self.assertEqual(full.iloc[0]["n_rows"], 2)
        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts.iloc[0]["n_pets"], 2)

    def test_writer_is_deterministic_and_includes_scope_guardrails(self):
        with tempfile.TemporaryDirectory() as directory:
            outdir = Path(directory) / "quality"
            report = Path(directory) / "report.md"
            save_audit(self.audit, outdir, report)
            self.assertEqual(
                {path.name for path in outdir.iterdir()},
                {
                    "summary.json",
                    "duplicate_groups.csv",
                    "pet_metadata.csv",
                    "partition_overlap.csv",
                    "near_duplicate_pairs.csv",
                },
            )
            text = report.read_text(encoding="utf-8")
            self.assertIn("**PASS WITH WARNINGS**", text)
            self.assertIn("does not claim to detect semantic paraphrases", text)
            self.assertIn("göğüs", text)
            self.assertIn("gaz çıkarmak", text)
            self.assertIn("review candidates, not automatically confirmed leakage", text)
            self.assertIn(
                "bodily functions \\| physical/mental attributes", text
            )

            committed_outdir = ROOT / "nlptrio_results" / "data_quality"
            for generated in outdir.iterdir():
                with self.subTest(generated=generated.name):
                    self.assertEqual(
                        generated.read_text(encoding="utf-8"),
                        (committed_outdir / generated.name).read_text(encoding="utf-8"),
                    )
            self.assertEqual(
                text,
                (ROOT / "docs" / "data_quality_audit.md").read_text(
                    encoding="utf-8"
                ),
            )


if __name__ == "__main__":
    unittest.main()
