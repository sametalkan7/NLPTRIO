import argparse
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from NLPTRIO_experiments import (
    BOUNDARY,
    comma_separated_conditions,
    comma_separated_ints,
    group_folds,
    load_data,
    masked_text,
    original_text,
    paired_bootstrap,
    positive_int,
    scores,
    selected_mask_indices,
)


def marked(term):
    return f"context {BOUNDARY}{term}{BOUNDARY} ending"


class DataLoadingTests(unittest.TestCase):
    def write_csv(self, frame, directory):
        path = Path(directory) / "fixture.csv"
        frame.to_csv(path, index=False)
        return path

    def test_load_data_normalizes_schema_and_adds_metadata(self):
        frame = pd.DataFrame(
            {
                "text": [marked("ifade"), marked("başka")],
                "label": ["0", "1"],
                "pet": [" ifade ", "başka"],
                "id": [10, 11],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_csv(frame, directory)
            loaded = load_data(path)

        self.assertEqual(
            list(loaded.columns), ["TEXT", "LABEL", "PET", "ID", "CATEGORY", "ROW_INDEX"]
        )
        self.assertEqual(loaded["PET"].tolist(), ["ifade", "başka"])
        self.assertEqual(loaded["LABEL"].tolist(), [0, 1])
        self.assertEqual(loaded["CATEGORY"].tolist(), ["unknown", "unknown"])
        self.assertEqual(loaded["ROW_INDEX"].tolist(), [0, 1])
        self.assertEqual(loaded.attrs["source_csv_path"], str(path))

    def test_load_data_rejects_invalid_inputs(self):
        valid = pd.DataFrame(
            {
                "TEXT": [marked("ifade"), marked("başka")],
                "LABEL": [0, 1],
                "PET": ["ifade", "başka"],
                "ID": [1, 2],
            }
        )
        invalid_cases = {
            "missing column": valid.drop(columns="PET"),
            "non-binary label": valid.assign(LABEL=[0, 2]),
            "duplicate ID": valid.assign(ID=[1, 1]),
            "missing span": valid.assign(TEXT=["plain text", marked("başka")]),
            "empty PET": valid.assign(PET=["   ", "başka"]),
        }

        with tempfile.TemporaryDirectory() as directory:
            for name, frame in invalid_cases.items():
                with self.subTest(case=name):
                    path = self.write_csv(frame, directory)
                    with self.assertRaises(ValueError):
                        load_data(path)


class TextTransformationTests(unittest.TestCase):
    def test_original_text_removes_only_boundary_markers(self):
        source = f"önce {BOUNDARY}hedef ifade{BOUNDARY} sonra"
        self.assertEqual(original_text(source), "önce hedef ifade sonra")

    def test_masked_text_replaces_exactly_one_full_span(self):
        source = f"önce {BOUNDARY}çok sözcüklü hedef{BOUNDARY} sonra"
        self.assertEqual(
            masked_text(source), f"önce {BOUNDARY} [MASK] {BOUNDARY} sonra"
        )

    def test_masked_text_rejects_missing_or_multiple_spans(self):
        with self.assertRaises(ValueError):
            masked_text("işaretlenmemiş metin")
        with self.assertRaises(ValueError):
            masked_text(f"{marked('bir')} ve {marked('iki')}")


class SplitAndMaskSelectionTests(unittest.TestCase):
    @staticmethod
    def balanced_group_frame():
        rows = []
        for group in range(20):
            for label in (0, 1, 0, 1):
                rows.append(
                    {
                        "TEXT": marked(f"pet-{group}"),
                        "PET": f"pet-{group}",
                        "LABEL": label,
                    }
                )
        frame = pd.DataFrame(rows)
        frame["ROW_INDEX"] = np.arange(len(frame))
        return frame

    def test_group_folds_are_deterministic_group_disjoint_and_complete(self):
        frame = self.balanced_group_frame()
        first = group_folds(frame, split_seed=42)
        second = group_folds(frame, split_seed=42)

        self.assertEqual(len(first), 5)
        held_out_rows = []
        for split_a, split_b in zip(first, second):
            for idx_a, idx_b in zip(split_a, split_b):
                np.testing.assert_array_equal(idx_a, idx_b)

            train, validation, test = split_a
            held_out_rows.extend(test.tolist())
            pet_sets = [set(frame.iloc[idx]["PET"]) for idx in split_a]
            self.assertTrue(pet_sets[0].isdisjoint(pet_sets[1]))
            self.assertTrue(pet_sets[0].isdisjoint(pet_sets[2]))
            self.assertTrue(pet_sets[1].isdisjoint(pet_sets[2]))
            self.assertEqual(
                set(train) | set(validation) | set(test), set(range(len(frame)))
            )

        self.assertEqual(sorted(held_out_rows), list(range(len(frame))))

    def test_mask_selection_is_seeded_and_condition_aware(self):
        frame = self.balanced_group_frame()
        expected_size = round(len(frame) * 0.30)

        standard = selected_mask_indices(frame, "standard", seed=7)
        first = selected_mask_indices(frame, "uniform", seed=7)
        second = selected_mask_indices(frame, "uniform", seed=7)
        another_seed = selected_mask_indices(frame, "uniform", seed=8)
        ambiguity = selected_mask_indices(frame, "ambiguity", seed=7)

        self.assertEqual(standard, set())
        self.assertEqual(len(first), expected_size)
        self.assertEqual(first, second)
        self.assertNotEqual(first, another_seed)
        self.assertEqual(len(ambiguity), expected_size)
        self.assertTrue(ambiguity.issubset(set(frame["ROW_INDEX"])))

    def test_ambiguity_selection_uses_training_labels_only(self):
        frame = pd.DataFrame(
            {
                "ROW_INDEX": range(10),
                "PET": ["ambiguous"] * 6 + ["single-label"] * 4,
                "LABEL": [0, 1, 0, 1, 0, 1] + [1] * 4,
            }
        )
        selected = selected_mask_indices(
            frame, "ambiguity", seed=11, mask_fraction=0.50
        )
        self.assertTrue(selected.issubset(set(range(6))))

        with self.assertRaises(ValueError):
            selected_mask_indices(frame, "ambiguity", seed=11, mask_fraction=0.80)
        with self.assertRaises(ValueError):
            selected_mask_indices(frame, "unsupported", seed=11)
        with self.assertRaises(ValueError):
            selected_mask_indices(frame, "uniform", seed=11, mask_fraction=-0.01)
        with self.assertRaises(ValueError):
            selected_mask_indices(frame, "uniform", seed=11, mask_fraction=1.01)


class CommandLineParsingTests(unittest.TestCase):
    def test_positive_integer_parser(self):
        self.assertEqual(positive_int("3"), 3)
        for value in ("0", "-1", "not-a-number"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                positive_int(value)

    def test_seed_parser_accepts_nonempty_integer_lists(self):
        self.assertEqual(comma_separated_ints("42, 123,2026"), [42, 123, 2026])
        for value in ("", " , ", "42,bad"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                comma_separated_ints(value)

    def test_condition_parser_rejects_unknown_empty_or_duplicate_values(self):
        self.assertEqual(
            comma_separated_conditions("standard, uniform"),
            ["standard", "uniform"],
        )
        for value in ("", "standard,unknown", "uniform,uniform"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                comma_separated_conditions(value)


class MetricsTests(unittest.TestCase):
    def test_scores_use_stable_binary_label_order(self):
        result = scores([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertEqual(result["confusion_matrix_0_1"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 4 / 5) / 2)
        self.assertAlmostEqual(result["class_0_precision"], 1.0)
        self.assertAlmostEqual(result["class_1_recall"], 1.0)

    def test_paired_bootstrap_is_deterministic_and_reports_direction(self):
        rows = []
        labels = [0, 1, 0, 1, 0, 1, 0, 1]
        pets = ["a", "a", "b", "b", "c", "c", "d", "d"]
        standard = [1] * 8
        improved = labels
        for condition, predictions in (
            ("standard", standard),
            ("uniform", improved),
        ):
            for index, (label, pet, prediction) in enumerate(
                zip(labels, pets, predictions)
            ):
                rows.append(
                    {
                        "condition": condition,
                        "seed": 42,
                        "ROW_INDEX": index,
                        "PET": pet,
                        "LABEL": label,
                        "pred": prediction,
                    }
                )
        frame = pd.DataFrame(rows)

        first = paired_bootstrap(frame, "standard", "uniform", iters=100, seed=9)
        second = paired_bootstrap(frame, "standard", "uniform", iters=100, seed=9)

        self.assertEqual(first, second)
        self.assertEqual(first["comparison"], "uniform minus standard")
        self.assertEqual(first["seeds"], [42])
        self.assertEqual(first["n_pets"], 4)
        self.assertGreater(first["observed_mean_seed_difference"], 0)
        self.assertTrue(first["practical_gain_ge_0_02"])

    def test_paired_bootstrap_rejects_misaligned_rows(self):
        frame = pd.DataFrame(
            [
                ["standard", 42, 0, "a", 0, 0],
                ["uniform", 42, 1, "a", 0, 0],
            ],
            columns=["condition", "seed", "ROW_INDEX", "PET", "LABEL", "pred"],
        )
        with self.assertRaises(ValueError):
            paired_bootstrap(frame, "standard", "uniform", iters=10)

    def test_paired_bootstrap_rejects_incomplete_seed_pairs(self):
        frame = pd.DataFrame(
            [
                ["standard", 42, 0, "a", 0, 0],
                ["standard", 123, 0, "a", 0, 0],
                ["uniform", 42, 0, "a", 0, 0],
            ],
            columns=["condition", "seed", "ROW_INDEX", "PET", "LABEL", "pred"],
        )
        with self.assertRaisesRegex(ValueError, "identical seed sets"):
            paired_bootstrap(frame, "standard", "uniform", iters=10)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            paired_bootstrap(frame, "standard", "uniform", iters=0)


if __name__ == "__main__":
    unittest.main()
