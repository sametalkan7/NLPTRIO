import tempfile
import unittest
from pathlib import Path

import pandas as pd

from NLPTRIO_error_analysis import (
    build_analysis,
    load_predictions,
    save_analysis,
)


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "nlptrio_results" / "baseline_predictions.csv"
SELECTED = ROOT / "nlptrio_results" / "selected_30_baseline_errors.csv"


class ErrorAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analysis = build_analysis(PREDICTIONS, SELECTED)

    def test_model_summary_matches_committed_evidence(self):
        summary = self.analysis["model_summary"].set_index("model")
        self.assertEqual(summary.loc["majority", "errors"], 979)
        self.assertEqual(summary.loc["tfidf_logreg", "errors"], 970)
        self.assertAlmostEqual(summary.loc["majority", "macro_f1"], 0.3742614949910095)
        self.assertAlmostEqual(
            summary.loc["tfidf_logreg", "macro_f1"], 0.40874259839777083
        )

    def test_disagreement_decomposes_all_rows(self):
        disagreement = self.analysis["disagreement"]
        self.assertEqual(
            disagreement["both_correct"]
            + disagreement["both_wrong"]
            + disagreement["tfidf_only_correct"]
            + disagreement["majority_only_correct"],
            2436,
        )
        self.assertEqual(disagreement["prediction_changes"], 65)
        self.assertEqual(disagreement["tfidf_only_correct"], 37)
        self.assertEqual(disagreement["majority_only_correct"], 28)
        self.assertEqual(disagreement["net_error_reduction"], 9)
        self.assertEqual(len(self.analysis["changed_predictions"]), 65)

    def test_tfidf_macro_f1_improves_in_every_fold(self):
        folds = self.analysis["fold_comparison"]
        self.assertEqual(folds["fold"].tolist(), [0, 1, 2, 3, 4])
        self.assertTrue(folds["macro_f1_delta_tfidf_minus_majority"].gt(0).all())
        self.assertAlmostEqual(
            folds["macro_f1_delta_tfidf_minus_majority"].min(),
            0.013038992275684558,
        )
        self.assertAlmostEqual(
            folds["macro_f1_delta_tfidf_minus_majority"].max(),
            0.06746099636518982,
        )

    def test_pet_error_changes_are_concentrated(self):
        changes = self.analysis["pet_changes"]
        self.assertEqual(changes["pets_with_fewer_errors"], 12)
        self.assertEqual(changes["pets_with_same_errors"], 47)
        self.assertEqual(changes["pets_with_more_errors"], 11)
        self.assertEqual(changes["net_error_delta"], -9)

    def test_category_pet_and_selected_summaries_are_complete(self):
        categories = self.analysis["category_summary"]
        pets = self.analysis["pet_summary"]
        selected = self.analysis["selected_sample"]
        self.assertEqual(len(categories), 18)
        self.assertEqual(len(pets), 70)
        self.assertEqual(selected["n_selected"], 30)
        self.assertEqual(selected["unique_source_ids"], 30)
        self.assertEqual(selected["false_positives"], 21)
        self.assertEqual(selected["false_negatives"], 9)
        self.assertAlmostEqual(selected["false_positive_coverage"], 21 / 942)
        self.assertAlmostEqual(selected["false_negative_coverage"], 9 / 28)
        self.assertAlmostEqual(selected["false_negative_share_selected"], 9 / 30)
        self.assertAlmostEqual(selected["false_negative_share_all_errors"], 28 / 970)
        self.assertGreater(selected["false_negative_enrichment"], 10)
        self.assertEqual(selected["missing_error_topics"], ["sexual activity"])

    def test_writer_creates_deterministic_outputs_and_guardrails(self):
        with tempfile.TemporaryDirectory() as directory:
            outdir = Path(directory) / "analysis"
            report = Path(directory) / "report.md"
            save_analysis(self.analysis, outdir, report)

            self.assertEqual(
                {path.name for path in outdir.iterdir()},
                {
                    "model_summary.csv",
                    "fold_comparison.csv",
                    "category_summary.csv",
                    "pet_summary.csv",
                    "changed_predictions.csv",
                    "analysis_summary.json",
                },
            )
            text = report.read_text(encoding="utf-8")
            self.assertIn("TF-IDF changes only **65 / 2436**", text)
            self.assertIn("descriptive", text)
            self.assertIn("do **not** establish why a model failed", text)
            self.assertIn("10.39× enrichment", text)
            self.assertIn("stay unchanged for **47**", text)

            committed_outdir = ROOT / "nlptrio_results" / "error_analysis"
            for generated in outdir.iterdir():
                with self.subTest(generated=generated.name):
                    self.assertEqual(
                        generated.read_text(encoding="utf-8"),
                        (committed_outdir / generated.name).read_text(encoding="utf-8"),
                    )
            self.assertEqual(
                text,
                (ROOT / "docs" / "baseline_error_analysis.md").read_text(
                    encoding="utf-8"
                ),
            )

    def test_loader_rejects_misaligned_prediction_rows(self):
        predictions = pd.read_csv(PREDICTIONS)
        bad = predictions.drop(predictions.index[-1])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            bad.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "not aligned"):
                load_predictions(path)


if __name__ == "__main__":
    unittest.main()
