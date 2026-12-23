#!/usr/bin/env python3
"""Build deterministic descriptive analysis from committed OOF baseline predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


EXPECTED_MODELS = ("majority", "tfidf_logreg")
REQUIRED_COLUMNS = {
    "ROW_INDEX",
    "ID",
    "PET",
    "CATEGORY",
    "TEXT",
    "LABEL",
    "fold",
    "model",
    "predicted_label",
    "error_type",
}


def macro_f1(frame):
    return float(
        f1_score(
            frame["LABEL"],
            frame["predicted_label"],
            labels=[0, 1],
            average="macro",
            zero_division=0,
        )
    )


def expected_error_types(frame):
    return np.select(
        [
            frame["LABEL"].eq(frame["predicted_label"]),
            frame["LABEL"].eq(0),
        ],
        ["correct", "false_positive"],
        default="false_negative",
    )


def load_predictions(path):
    predictions = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(predictions.columns)
    if missing:
        raise ValueError(f"Prediction file is missing columns: {sorted(missing)}")
    if set(predictions["model"]) != set(EXPECTED_MODELS):
        raise ValueError(
            f"Expected models {list(EXPECTED_MODELS)}, got "
            f"{sorted(predictions['model'].unique())}"
        )
    if not set(predictions["LABEL"].unique()).issubset({0, 1}):
        raise ValueError("LABEL must contain only 0 and 1")
    if not set(predictions["predicted_label"].unique()).issubset({0, 1}):
        raise ValueError("predicted_label must contain only 0 and 1")

    expected_errors = expected_error_types(predictions)
    if not np.array_equal(predictions["error_type"].to_numpy(), expected_errors):
        raise ValueError("Recorded error_type values do not match labels and predictions")

    reference = None
    metadata_columns = ["ROW_INDEX", "ID", "PET", "CATEGORY", "TEXT", "LABEL", "fold"]
    for model_name in EXPECTED_MODELS:
        frame = predictions.loc[predictions["model"].eq(model_name)].sort_values(
            "ROW_INDEX"
        )
        if frame["ROW_INDEX"].duplicated().any():
            raise ValueError(f"Duplicate ROW_INDEX values for {model_name}")
        metadata = frame[metadata_columns].reset_index(drop=True)
        if reference is None:
            reference = metadata
        elif not metadata.equals(reference):
            raise ValueError("Model predictions are not aligned to identical source rows")
    return predictions


def model_summary(predictions):
    rows = []
    for model_name in EXPECTED_MODELS:
        frame = predictions.loc[predictions["model"].eq(model_name)]
        rows.append(
            {
                "model": model_name,
                "n_examples": int(len(frame)),
                "n_pets": int(frame["PET"].nunique()),
                "macro_f1": macro_f1(frame),
                "errors": int(frame["error_type"].ne("correct").sum()),
                "false_positives": int(
                    frame["error_type"].eq("false_positive").sum()
                ),
                "false_negatives": int(
                    frame["error_type"].eq("false_negative").sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def category_summary(predictions):
    rows = []
    for (model_name, category), frame in predictions.groupby(
        ["model", "CATEGORY"], sort=True
    ):
        rows.append(
            {
                "model": model_name,
                "category": category,
                "n_examples": int(len(frame)),
                "n_pets": int(frame["PET"].nunique()),
                "label_0": int(frame["LABEL"].eq(0).sum()),
                "label_1": int(frame["LABEL"].eq(1).sum()),
                "macro_f1": macro_f1(frame),
                "errors": int(frame["error_type"].ne("correct").sum()),
                "false_positives": int(
                    frame["error_type"].eq("false_positive").sum()
                ),
                "false_negatives": int(
                    frame["error_type"].eq("false_negative").sum()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "errors"], ascending=[True, False])


def fold_comparison(predictions):
    rows = []
    for fold in sorted(predictions["fold"].unique()):
        row = {"fold": int(fold)}
        for model_name in EXPECTED_MODELS:
            frame = predictions.loc[
                predictions["fold"].eq(fold)
                & predictions["model"].eq(model_name)
            ]
            row[f"{model_name}_macro_f1"] = macro_f1(frame)
            row[f"{model_name}_errors"] = int(
                frame["error_type"].ne("correct").sum()
            )
        row["macro_f1_delta_tfidf_minus_majority"] = (
            row["tfidf_logreg_macro_f1"] - row["majority_macro_f1"]
        )
        row["error_delta_tfidf_minus_majority"] = (
            row["tfidf_logreg_errors"] - row["majority_errors"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def pet_summary(predictions):
    metadata = (
        predictions.loc[predictions["model"].eq(EXPECTED_MODELS[0])]
        .groupby("PET", sort=True)
        .agg(
            category=("CATEGORY", lambda values: " | ".join(sorted(set(values)))),
            n_examples=("ROW_INDEX", "size"),
            label_0=("LABEL", lambda values: int(values.eq(0).sum())),
            label_1=("LABEL", lambda values: int(values.eq(1).sum())),
        )
    )
    output = metadata.copy()
    for model_name in EXPECTED_MODELS:
        grouped = predictions.loc[predictions["model"].eq(model_name)].groupby(
            "PET", sort=True
        )
        output[f"{model_name}_errors"] = grouped["error_type"].apply(
            lambda values: int(values.ne("correct").sum())
        )
        output[f"{model_name}_macro_f1"] = pd.Series(
            {pet: macro_f1(frame) for pet, frame in grouped}
        )
    output["error_delta_tfidf_minus_majority"] = (
        output["tfidf_logreg_errors"] - output["majority_errors"]
    )
    return (
        output.reset_index()
        .sort_values(["error_delta_tfidf_minus_majority", "PET"])
        .reset_index(drop=True)
    )


def pet_change_summary(pets):
    delta = pets["error_delta_tfidf_minus_majority"]
    return {
        "pets_with_fewer_errors": int(delta.lt(0).sum()),
        "pets_with_same_errors": int(delta.eq(0).sum()),
        "pets_with_more_errors": int(delta.gt(0).sum()),
        "net_error_delta": int(delta.sum()),
    }


def disagreement_analysis(predictions):
    reference = (
        predictions.loc[predictions["model"].eq("tfidf_logreg")]
        .set_index("ROW_INDEX")
        .sort_index()
    )
    wide = predictions.pivot(
        index="ROW_INDEX", columns="model", values="predicted_label"
    ).sort_index()
    majority_correct = wide["majority"].eq(reference["LABEL"])
    tfidf_correct = wide["tfidf_logreg"].eq(reference["LABEL"])
    changed = wide["majority"].ne(wide["tfidf_logreg"])

    outcome = np.select(
        [
            majority_correct & tfidf_correct,
            ~majority_correct & ~tfidf_correct,
            ~majority_correct & tfidf_correct,
        ],
        ["both_correct", "both_wrong", "tfidf_only_correct"],
        default="majority_only_correct",
    )
    rows = reference[
        ["ID", "PET", "CATEGORY", "TEXT", "LABEL", "fold"]
    ].copy()
    rows["majority_prediction"] = wide["majority"]
    rows["tfidf_prediction"] = wide["tfidf_logreg"]
    rows["outcome"] = outcome
    changed_rows = rows.loc[changed].reset_index()

    counts = pd.Series(outcome).value_counts()
    summary = {
        "both_correct": int(counts.get("both_correct", 0)),
        "both_wrong": int(counts.get("both_wrong", 0)),
        "tfidf_only_correct": int(counts.get("tfidf_only_correct", 0)),
        "majority_only_correct": int(counts.get("majority_only_correct", 0)),
        "prediction_changes": int(changed.sum()),
        "net_error_reduction": int(
            counts.get("tfidf_only_correct", 0)
            - counts.get("majority_only_correct", 0)
        ),
    }
    return summary, changed_rows


def selected_sample_summary(selected_path, predictions):
    selected = pd.read_csv(selected_path)
    required = {
        "source_id",
        "dataset_topic",
        "error_direction",
        "model",
    }
    missing = required - set(selected.columns)
    if missing:
        raise ValueError(f"Selected-error file is missing columns: {sorted(missing)}")
    source_errors = predictions.loc[
        predictions["model"].eq("tfidf_logreg")
        & predictions["error_type"].ne("correct")
    ]
    if not selected["source_id"].isin(source_errors["ID"]).all():
        raise ValueError("Selected-error rows are not traceable to TF-IDF errors")
    selected_false_positives = int(
        selected["error_direction"].eq("false_positive").sum()
    )
    selected_false_negatives = int(
        selected["error_direction"].eq("false_negative").sum()
    )
    all_false_positives = int(source_errors["error_type"].eq("false_positive").sum())
    all_false_negatives = int(source_errors["error_type"].eq("false_negative").sum())
    selected_fn_share = selected_false_negatives / len(selected)
    all_fn_share = all_false_negatives / len(source_errors)
    all_topics = set(source_errors["CATEGORY"])
    selected_topics = set(selected["dataset_topic"])
    return {
        "n_selected": int(len(selected)),
        "unique_source_ids": int(selected["source_id"].nunique()),
        "false_positives": selected_false_positives,
        "false_negatives": selected_false_negatives,
        "topics": {
            str(key): int(value)
            for key, value in selected["dataset_topic"].value_counts().items()
        },
        "missing_error_topics": sorted(all_topics - selected_topics),
        "selection_fraction_of_all_tfidf_errors": float(
            len(selected) / len(source_errors)
        ),
        "false_positive_coverage": float(
            selected_false_positives / all_false_positives
        ),
        "false_negative_coverage": float(
            selected_false_negatives / all_false_negatives
        ),
        "false_negative_share_selected": float(selected_fn_share),
        "false_negative_share_all_errors": float(all_fn_share),
        "false_negative_enrichment": float(selected_fn_share / all_fn_share),
    }


def markdown_table(frame, columns, labels=None, float_columns=None):
    labels = labels or columns
    float_columns = set(float_columns or [])
    rows = ["| " + " | ".join(labels) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame[columns].itertuples(index=False, name=None):
        formatted = []
        for column, value in zip(columns, row):
            formatted.append(f"{value:.4f}" if column in float_columns else str(value))
        rows.append("| " + " | ".join(formatted) + " |")
    return "\n".join(rows)


def render_markdown(summary, folds, categories, pets, pet_changes, selected):
    majority = summary.loc[summary["model"].eq("majority")].iloc[0]
    tfidf = summary.loc[summary["model"].eq("tfidf_logreg")].iloc[0]
    disagreement = summary.attrs["disagreement"]
    tfidf_categories = categories.loc[categories["model"].eq("tfidf_logreg")]
    improved_folds = int(folds["macro_f1_delta_tfidf_minus_majority"].gt(0).sum())
    improved = pets.loc[pets["error_delta_tfidf_minus_majority"].lt(0)].head(10)
    worsened = pets.loc[pets["error_delta_tfidf_minus_majority"].gt(0)].sort_values(
        ["error_delta_tfidf_minus_majority", "PET"], ascending=[False, True]
    ).head(10)

    return f"""# Baseline Error Analysis

This report is generated deterministically from the committed out-of-fold predictions. It is descriptive: category and PET associations do **not** establish why a model failed.

## Main findings

- TF-IDF macro-F1 is `{tfidf.macro_f1:.4f}`, compared with `{majority.macro_f1:.4f}` for the majority baseline.
- TF-IDF changes only **{disagreement['prediction_changes']} / {int(tfidf.n_examples)}** majority decisions.
- Those changes fix **{disagreement['tfidf_only_correct']}** examples and break **{disagreement['majority_only_correct']}**, for a net reduction of **{disagreement['net_error_reduction']}** errors.
- TF-IDF macro-F1 is higher in **{improved_folds} / {len(folds)}** grouped folds; the fold deltas range from `{folds['macro_f1_delta_tfidf_minus_majority'].min():.4f}` to `{folds['macro_f1_delta_tfidf_minus_majority'].max():.4f}`.
- PET error counts decrease for **{pet_changes['pets_with_fewer_errors']}** groups, stay unchanged for **{pet_changes['pets_with_same_errors']}**, and increase for **{pet_changes['pets_with_more_errors']}**.
- TF-IDF still makes **{int(tfidf.errors)}** errors: {int(tfidf.false_positives)} false positives and {int(tfidf.false_negatives)} false negatives.
- The manually selected 30-row audit covers `{selected['selection_fraction_of_all_tfidf_errors']:.2%}` of TF-IDF errors and is not a representative performance estimate.

## Model summary

{markdown_table(summary, ['model', 'n_examples', 'n_pets', 'macro_f1', 'errors', 'false_positives', 'false_negatives'], float_columns=['macro_f1'])}

## Fold comparison

{markdown_table(folds, ['fold', 'majority_macro_f1', 'tfidf_logreg_macro_f1', 'macro_f1_delta_tfidf_minus_majority', 'majority_errors', 'tfidf_logreg_errors', 'error_delta_tfidf_minus_majority'], float_columns=['majority_macro_f1', 'tfidf_logreg_macro_f1', 'macro_f1_delta_tfidf_minus_majority'])}

## Majority vs TF-IDF outcomes

| Outcome | Examples |
|---|---:|
| Both correct | {disagreement['both_correct']} |
| Both wrong | {disagreement['both_wrong']} |
| TF-IDF only correct | {disagreement['tfidf_only_correct']} |
| Majority only correct | {disagreement['majority_only_correct']} |

## TF-IDF errors by dataset topic

{markdown_table(tfidf_categories, ['category', 'n_examples', 'n_pets', 'label_0', 'label_1', 'macro_f1', 'errors', 'false_positives', 'false_negatives'], float_columns=['macro_f1'])}

## PET groups with fewer errors than majority

{markdown_table(improved, ['PET', 'category', 'n_examples', 'majority_errors', 'tfidf_logreg_errors', 'error_delta_tfidf_minus_majority'])}

## PET groups with more errors than majority

{markdown_table(worsened, ['PET', 'category', 'n_examples', 'majority_errors', 'tfidf_logreg_errors', 'error_delta_tfidf_minus_majority'])}

## Selected 30-row audit

- Unique source rows: {selected['unique_source_ids']}
- False positives: {selected['false_positives']}
- False negatives: {selected['false_negatives']}
- Coverage of all false positives: {selected['false_positive_coverage']:.2%}
- Coverage of all false negatives: {selected['false_negative_coverage']:.2%}
- False-negative share: {selected['false_negative_share_selected']:.2%} in the selected set vs {selected['false_negative_share_all_errors']:.2%} among all TF-IDF errors ({selected['false_negative_enrichment']:.2f}× enrichment)
- Topic counts: {json.dumps(selected['topics'], ensure_ascii=False, sort_keys=True)}
- Error topics absent from the selected set: {', '.join(selected['missing_error_topics']) or 'none'}

## Interpretation guardrails

- The dataset topic is metadata, not a verified causal error explanation.
- Per-PET scores can be unstable for small groups and must be read with `n_examples` and label counts.
- Fold-to-fold consistency is descriptive here; it does not replace the planned paired PET-cluster inference for the BERTurk comparison.
- The selected 30 rows are a curated inspection set, not a random sample; false negatives are intentionally overrepresented.
- BERTurk pilot validation values and these baseline out-of-fold test values use different evaluation stages and must not be compared as if they were one controlled test.
"""


def build_analysis(predictions_path, selected_path):
    predictions = load_predictions(predictions_path)
    summary = model_summary(predictions)
    folds = fold_comparison(predictions)
    categories = category_summary(predictions)
    pets = pet_summary(predictions)
    pet_changes = pet_change_summary(pets)
    disagreement, changed_rows = disagreement_analysis(predictions)
    selected = selected_sample_summary(selected_path, predictions)
    summary.attrs["disagreement"] = disagreement
    return {
        "model_summary": summary,
        "fold_comparison": folds,
        "category_summary": categories,
        "pet_summary": pets,
        "pet_changes": pet_changes,
        "changed_predictions": changed_rows,
        "disagreement": disagreement,
        "selected_sample": selected,
    }


def save_analysis(analysis, outdir, report_path):
    outdir = Path(outdir)
    report_path = Path(report_path)
    outdir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    analysis["model_summary"].to_csv(outdir / "model_summary.csv", index=False)
    analysis["fold_comparison"].to_csv(outdir / "fold_comparison.csv", index=False)
    analysis["category_summary"].to_csv(outdir / "category_summary.csv", index=False)
    analysis["pet_summary"].to_csv(outdir / "pet_summary.csv", index=False)
    analysis["changed_predictions"].to_csv(
        outdir / "changed_predictions.csv", index=False
    )
    payload = {
        "disagreement": analysis["disagreement"],
        "pet_changes": analysis["pet_changes"],
        "selected_sample": analysis["selected_sample"],
    }
    (outdir / "analysis_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report_path.write_text(
        render_markdown(
            analysis["model_summary"],
            analysis["fold_comparison"],
            analysis["category_summary"],
            analysis["pet_summary"],
            analysis["pet_changes"],
            analysis["selected_sample"],
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", default="nlptrio_results/baseline_predictions.csv"
    )
    parser.add_argument(
        "--selected", default="nlptrio_results/selected_30_baseline_errors.csv"
    )
    parser.add_argument("--outdir", default="nlptrio_results/error_analysis")
    parser.add_argument("--report", default="docs/baseline_error_analysis.md")
    args = parser.parse_args()

    analysis = build_analysis(args.predictions, args.selected)
    save_analysis(analysis, args.outdir, args.report)
    print(
        f"Wrote analysis for {len(analysis['pet_summary'])} PET groups to "
        f"{args.outdir} and {args.report}."
    )


if __name__ == "__main__":
    main()
