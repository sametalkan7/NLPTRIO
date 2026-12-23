"""Integrity validation tests for NLPTRIO baseline, pilot, and final results."""
import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "nlptrio_results"


def test_midproject_artifacts():
    baseline = json.loads((RESULTS / "baseline_summary.json").read_text(encoding="utf-8"))
    pilot = json.loads((RESULTS / "berturk_runs.json").read_text(encoding="utf-8"))
    assert baseline and "majority" in baseline and "tfidf_logreg" in baseline
    assert len(pilot) == 3, f"Expected 3 fold-0 pilot runs, got {len(pilot)}"


def test_final_artifacts():
    full_runs = json.loads((RESULTS / "berturk_full_runs.json").read_text(encoding="utf-8"))
    assert len(full_runs) == 60, f"Expected 60 final runs (4 conds x 5 folds x 3 seeds), got {len(full_runs)}"

    preds = pd.read_csv(RESULTS / "berturk_predictions.csv")
    expected_rows = 4 * 3 * 2436
    assert len(preds) == expected_rows, f"Expected {expected_rows} OOF prediction rows, got {len(preds)}"

    main_res = json.loads((RESULTS / "final_main_results.json").read_text(encoding="utf-8"))
    assert len(main_res) == 6, f"Expected 6 systems in final_main_results.json, got {len(main_res)}"

    paired = json.loads((RESULTS / "final_paired_comparisons.json").read_text(encoding="utf-8"))
    assert len(paired) >= 5, "Expected paired PET-cluster bootstrap comparisons"

    err_30 = pd.read_csv(RESULTS / "final_selected_30_errors.csv")
    assert len(err_30) >= 30, f"Expected >=30 selected final errors, got {len(err_30)}"

    for fig in [
        "fig1_main_results.png",
        "fig2_paired_deltas.png",
        "fig3_ablation_context.png",
        "fig4_error_comparison.png",
    ]:
        assert (RESULTS / "final_figures" / fig).exists(), f"Missing figure: {fig}"


if __name__ == "__main__":
    test_midproject_artifacts()
    test_final_artifacts()
    print("PASS: all baseline, pilot, and final 60-run results & figures verified.")
