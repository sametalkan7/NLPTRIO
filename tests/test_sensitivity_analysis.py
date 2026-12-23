import unittest

import pandas as pd

from NLPTRIO_sensitivity_analysis import (
    prepare_predictions,
    summarize,
    validate_coverage,
    SOURCE,
)


class TestSensitivityAnalysis(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame({
            "ROW_INDEX": [0, 1, 2, 3],
            "LABEL": [1, 0, 1, 0],
            "condition": ["standard"] * 4,
            "seed": [42] * 4,
            "fold": [0] * 4,
            "pred": [1, 1, 1, 0],
            "prob_euph": [0.8, 0.7, 0.9, 0.2],
            "prob_euph_test_pet_masked": [
                0.3, 0.2, 0.8, 0.1
            ],
        })

    def test_prediction_flip_rate(self):
        result = summarize(
            prepare_predictions(self.data)
        )

        self.assertEqual(result["flip_count"], 2)
        self.assertAlmostEqual(result["flip_rate"], 0.5)

    def test_correctness_transitions(self):
        result = summarize(
            prepare_predictions(self.data)
        )

        self.assertEqual(
            result["correct_to_incorrect"], 1
        )
        self.assertEqual(
            result["incorrect_to_correct"], 1
        )
        self.assertAlmostEqual(
            result["accuracy_delta"], 0.0
        )

    def test_probability_shift(self):
        result = summarize(
            prepare_predictions(self.data)
        )

        self.assertAlmostEqual(
            result["mean_abs_shift"], 0.3
        )

    def test_duplicate_rejected(self):
        invalid = pd.concat([
            self.data,
            self.data.iloc[[0]]
        ])

        with self.assertRaises(ValueError):
            prepare_predictions(invalid)

    def test_invalid_probability_rejected(self):
        invalid = self.data.copy()
        invalid.loc[0, "prob_euph"] = 1.5

        with self.assertRaises(ValueError):
            prepare_predictions(invalid)

    def test_missing_column_rejected(self):
        invalid = self.data.drop(
            columns=["LABEL"]
        )

        with self.assertRaises(ValueError):
            prepare_predictions(invalid)

    def test_real_oof_coverage(self):
        data = pd.read_csv(SOURCE, encoding="utf-8")
        data = prepare_predictions(data)

        validate_coverage(data)

        self.assertEqual(len(data), 29232)


if __name__ == "__main__":
    unittest.main()
