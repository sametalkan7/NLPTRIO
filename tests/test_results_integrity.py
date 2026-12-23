import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score


RESULTS = Path(__file__).resolve().parents[1] / "nlptrio_results"
EXPECTED_MODELS = {"majority", "tfidf_logreg"}
EXPECTED_FINAL_CONDITIONS = {"standard", "uniform_15", "uniform", "ambiguity"}
EXPECTED_SEEDS = {42, 123, 2026}


class ResultsIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictions = pd.read_csv(RESULTS / "baseline_predictions.csv")
        cls.summary = cls._load_json("baseline_summary.json")
        cls.error_summary = cls._load_json("baseline_error_summary.json")
        cls.pilot = cls._load_json("berturk_runs.json")
        cls.full_runs = cls._load_json("berturk_full_runs.json")
        cls.berturk_predictions = pd.read_csv(RESULTS / "berturk_predictions.csv")
        cls.final_main = cls._load_json("final_main_results.json")
        cls.final_paired = cls._load_json("final_paired_comparisons.json")

    @staticmethod
    def _load_json(name):
        return json.loads((RESULTS / name).read_text(encoding="utf-8"))

    def test_baseline_predictions_have_complete_oof_coverage(self):
        self.assertEqual(set(self.predictions["model"]), EXPECTED_MODELS)

        for model_name, frame in self.predictions.groupby("model"):
            with self.subTest(model=model_name):
                self.assertEqual(len(frame), 2436)
                self.assertEqual(frame["ROW_INDEX"].nunique(), 2436)
                self.assertEqual(set(frame["ROW_INDEX"]), set(range(2436)))
                self.assertEqual(frame["PET"].nunique(), 70)
                self.assertEqual(set(frame["fold"]), set(range(5)))

    def test_baseline_metrics_recompute_from_predictions(self):
        for model_name, frame in self.predictions.groupby("model"):
            with self.subTest(model=model_name):
                y_true = frame["LABEL"].to_numpy()
                y_pred = frame["predicted_label"].to_numpy()
                recorded = self.summary[model_name]

                actual_f1 = f1_score(
                    y_true,
                    y_pred,
                    labels=[0, 1],
                    average="macro",
                    zero_division=0,
                )
                actual_confusion = confusion_matrix(
                    y_true, y_pred, labels=[0, 1]
                ).tolist()

                self.assertAlmostEqual(
                    actual_f1, recorded["pooled_out_of_fold_macro_f1"], places=12
                )
                self.assertEqual(actual_confusion, recorded["pooled_confusion_matrix"])
                self.assertEqual(
                    len(frame), recorded["n_test_examples_all_folds"]
                )
                self.assertEqual(
                    frame["PET"].nunique(), recorded["n_test_pets_all_folds"]
                )

    def test_error_labels_and_exports_match_predictions(self):
        expected_error_type = np.select(
            [
                self.predictions["LABEL"].eq(self.predictions["predicted_label"]),
                self.predictions["LABEL"].eq(0),
            ],
            ["correct", "false_positive"],
            default="false_negative",
        )
        np.testing.assert_array_equal(
            self.predictions["error_type"].to_numpy(), expected_error_type
        )

        for model_name in EXPECTED_MODELS:
            with self.subTest(model=model_name):
                predicted_errors = self.predictions.loc[
                    self.predictions["model"].eq(model_name)
                    & self.predictions["error_type"].ne("correct")
                ]
                exported = pd.read_csv(
                    RESULTS / f"baseline_errors_{model_name}.csv"
                )
                recorded = self.error_summary[model_name]

                self.assertEqual(
                    set(exported["ROW_INDEX"]), set(predicted_errors["ROW_INDEX"])
                )
                self.assertTrue(exported["error_type"].ne("correct").all())
                self.assertEqual(len(exported), recorded["total_errors"])
                self.assertEqual(
                    int(exported["error_type"].eq("false_positive").sum()),
                    recorded["false_positives"],
                )
                self.assertEqual(
                    int(exported["error_type"].eq("false_negative").sum()),
                    recorded["false_negatives"],
                )
                self.assertEqual(
                    exported["error_category"].value_counts().to_dict(),
                    recorded["by_category"],
                )

    def test_selected_30_errors_are_traceable_to_tfidf_export(self):
        selected = pd.read_csv(RESULTS / "selected_30_baseline_errors.csv")
        errors = pd.read_csv(RESULTS / "baseline_errors_tfidf_logreg.csv")
        by_id = errors.set_index("ID")

        self.assertEqual(len(selected), 30)
        self.assertEqual(selected["source_id"].nunique(), 30)
        self.assertTrue(selected["source_id"].isin(by_id.index).all())
        self.assertTrue(selected["model"].eq("tfidf_logreg").all())

        for row in selected.itertuples(index=False):
            source = by_id.loc[row.source_id]
            with self.subTest(source_id=row.source_id):
                self.assertEqual(row.pet_expression, source["PET"])
                self.assertEqual(row.dataset_topic, source["CATEGORY"])
                self.assertEqual(row.gold_label, source["LABEL"])
                self.assertEqual(row.tfidf_prediction, source["predicted_label"])
                self.assertEqual(row.error_direction, source["error_type"])
                self.assertEqual(row.error_subcategory, source["error_category"])
                self.assertEqual(row.held_out_fold, source["fold"])
                self.assertEqual(
                    row.source_text_with_pet_markers.count("[PET_BOUNDARY]"), 2
                )

    def test_pilot_records_are_internally_consistent(self):
        self.assertEqual(
            {record["condition"] for record in self.pilot},
            {"standard", "uniform", "ambiguity"},
        )
        self.assertEqual(
            {(record["fold"], record["seed"]) for record in self.pilot}, {(0, 42)}
        )

        for record in self.pilot:
            with self.subTest(condition=record["condition"]):
                history = record["history"]
                best = max(history, key=lambda item: item["val_macro_f1"])
                self.assertEqual(len(history), record["epochs"])
                self.assertAlmostEqual(
                    record["best_val_f1"], best["val_macro_f1"], places=12
                )
                self.assertEqual(record["best_epoch"], best["epoch"])
                self.assertGreater(record["elapsed_training_seconds"], 0)
                expected_masked = (
                    0
                    if record["condition"] == "standard"
                    else round(record["train_sentences"] * 0.30)
                )
                self.assertEqual(
                    record["num_masked_train_sentences"], expected_masked
                )
                self.assertNotIn("macro_f1", record)
                self.assertNotIn("masked_test_diagnostic_macro_f1", record)

    def test_final_60_runs_and_oof_predictions_are_complete(self):
        self.assertEqual(len(self.full_runs), 60)
        self.assertEqual(
            {r["condition"] for r in self.full_runs}, EXPECTED_FINAL_CONDITIONS
        )
        self.assertEqual({int(r["seed"]) for r in self.full_runs}, EXPECTED_SEEDS)
        self.assertEqual({int(r["fold"]) for r in self.full_runs}, set(range(5)))

        expected_rows = len(EXPECTED_FINAL_CONDITIONS) * len(EXPECTED_SEEDS) * 2436
        self.assertEqual(len(self.berturk_predictions), expected_rows)
        for (cond, seed), frame in self.berturk_predictions.groupby(
            ["condition", "seed"]
        ):
            with self.subTest(condition=cond, seed=seed):
                self.assertEqual(len(frame), 2436)
                self.assertEqual(frame["ROW_INDEX"].nunique(), 2436)
                self.assertEqual(frame["PET"].nunique(), 70)

    def test_final_main_results_and_figures_match_predictions(self):
        self.assertEqual(len(self.final_main), 6)
        by_system = {row["system"]: row for row in self.final_main}
        for cond in EXPECTED_FINAL_CONDITIONS:
            with self.subTest(condition=cond):
                sub = self.berturk_predictions.loc[
                    self.berturk_predictions["condition"].eq(cond)
                ]
                seed_f1s = [
                    f1_score(
                        grp["LABEL"].to_numpy(),
                        grp["pred"].to_numpy(),
                        labels=[0, 1],
                        average="macro",
                        zero_division=0,
                    )
                    for _, grp in sub.groupby("seed")
                ]
                self.assertAlmostEqual(
                    float(np.mean(seed_f1s)),
                    by_system[cond]["test_oof_macro_f1_mean"],
                    places=12,
                )

        primary = next(
            p for p in self.final_paired if p["comparison"] == "uniform minus standard"
        )
        self.assertFalse(primary["claim_supported"])
        self.assertFalse(primary["interval_entirely_above_zero"])
        self.assertFalse(primary["practical_gain_ge_0_02"])

        err_30 = pd.read_csv(RESULTS / "final_selected_30_errors.csv")
        self.assertGreaterEqual(len(err_30), 30)
        for fig in (
            "fig1_main_results.png",
            "fig2_paired_deltas.png",
            "fig3_ablation_context.png",
            "fig4_error_comparison.png",
        ):
            with self.subTest(figure=fig):
                self.assertTrue((RESULTS / "final_figures" / fig).exists())


if __name__ == "__main__":
    unittest.main()
