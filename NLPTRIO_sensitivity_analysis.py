from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "nlptrio_results" / "berturk_predictions.csv"
OUTPUT = ROOT / "nlptrio_results" / "sensitivity_analysis"

CONDITIONS = ["standard", "uniform_15", "uniform", "ambiguity"]
SEEDS = {42, 123, 2026}

NAMES = {
    "standard": "Standard",
    "uniform_15": "Uniform 15%",
    "uniform": "Uniform 30%",
    "ambiguity": "Ambiguity 30%",
}


def prepare_predictions(df):
    required = {
        "ROW_INDEX", "LABEL", "condition", "seed", "fold",
        "pred", "prob_euph", "prob_euph_test_pet_masked"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.copy()

    if df[list(required)].isna().any().any():
        raise ValueError("Missing prediction values")

    if df.duplicated(["condition", "seed", "ROW_INDEX"]).any():
        raise ValueError("Duplicate OOF predictions")

    if not df["LABEL"].isin([0, 1]).all():
        raise ValueError("Invalid labels")

    if not df["pred"].isin([0, 1]).all():
        raise ValueError("Invalid predictions")

    for col in ["prob_euph", "prob_euph_test_pet_masked"]:
        if not df[col].between(0, 1).all():
            raise ValueError(f"Invalid probability: {col}")

    df["masked_pred"] = (
        df["prob_euph_test_pet_masked"] >= 0.5
    ).astype(int)

    df["abs_shift"] = (
        df["prob_euph"] - df["prob_euph_test_pet_masked"]
    ).abs()

    df["signed_shift"] = (
        df["prob_euph_test_pet_masked"] - df["prob_euph"]
    )

    df["flipped"] = df["pred"] != df["masked_pred"]

    df["normal_correct"] = df["pred"] == df["LABEL"]
    df["masked_correct"] = df["masked_pred"] == df["LABEL"]

    df["correct_to_incorrect"] = (
        df["normal_correct"] & ~df["masked_correct"]
    )

    df["incorrect_to_correct"] = (
        ~df["normal_correct"] & df["masked_correct"]
    )

    return df


def validate_coverage(df):
    if len(df) != 29232:
        raise ValueError(f"Unexpected row count: {len(df)}")

    if set(df["condition"]) != set(CONDITIONS):
        raise ValueError("Unexpected conditions")

    if set(df["seed"]) != SEEDS:
        raise ValueError("Unexpected seeds")

    reference = None

    for _, group in df.groupby(["condition", "seed"]):
        if len(group) != 2436:
            raise ValueError("Incomplete OOF coverage")

        if set(group["fold"]) != set(range(5)):
            raise ValueError("Missing folds")

        metadata = (
            group[["ROW_INDEX", "LABEL", "fold"]]
            .sort_values("ROW_INDEX")
            .reset_index(drop=True)
        )

        if reference is None:
            reference = metadata
        elif not reference.equals(metadata):
            raise ValueError("Misaligned OOF predictions")


def summarize(group):
    n = len(group)
    broken = int(group["correct_to_incorrect"].sum())
    fixed = int(group["incorrect_to_correct"].sum())
    flipped = int(group["flipped"].sum())

    if flipped != broken + fixed:
        raise ValueError("Inconsistent binary transitions")

    return {
        "n_predictions": n,
        "mean_abs_shift": group["abs_shift"].mean(),
        "median_abs_shift": group["abs_shift"].median(),
        "std_abs_shift": group["abs_shift"].std(ddof=0),
        "p90_abs_shift": group["abs_shift"].quantile(0.90),
        "p95_abs_shift": group["abs_shift"].quantile(0.95),
        "mean_signed_shift": group["signed_shift"].mean(),
        "flip_count": flipped,
        "flip_rate": flipped / n,
        "correct_to_incorrect": broken,
        "incorrect_to_correct": fixed,
        "normal_accuracy": group["normal_correct"].mean(),
        "masked_accuracy": group["masked_correct"].mean(),
        "accuracy_delta": (fixed - broken) / n,
    }


def grouped_summary(df, keys):
    rows = []

    for values, group in df.groupby(keys, sort=True):
        if not isinstance(values, tuple):
            values = (values,)

        row = dict(zip(keys, values))
        row.update(summarize(group))
        rows.append(row)

    return pd.DataFrame(rows)


def create_figures(df, summary, class_summary):
    labels = [NAMES[c] for c in CONDITIONS]

    ordered = summary.set_index("condition").loc[CONDITIONS]

    fig, ax = plt.subplots(figsize=(9, 5))

    values = ordered["flip_rate"].to_numpy() * 100
    bars = ax.bar(labels, values, color="#287D8E")

    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set_ylabel("Prediction flip rate (%)")
    ax.set_title("Prediction Stability Under Test PET Masking")
    ax.set_ylim(0, max(values) * 1.20 + 1)
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUTPUT / "flip_rates.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))

    distributions = [
        df.loc[df["condition"] == c, "abs_shift"].to_numpy()
        for c in CONDITIONS
    ]

    ax.boxplot(distributions, showfliers=False)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Absolute probability shift")
    ax.set_title("Distribution of Target-Masking Sensitivity")
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUTPUT / "probability_shift.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(CONDITIONS))
    width = 0.35

    for label, offset, name in [
        (0, -width / 2, "Literal"),
        (1, width / 2, "Euphemistic")
    ]:
        rows = (
            class_summary[class_summary["LABEL"] == label]
            .set_index("condition")
            .loc[CONDITIONS]
        )

        ax.bar(
            x + offset,
            rows["flip_rate"] * 100,
            width,
            label=name
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Prediction flip rate (%)")
    ax.set_title("Class-wise Masking Sensitivity")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUTPUT / "class_sensitivity.png", dpi=300)
    plt.close(fig)


def main():
    df = pd.read_csv(SOURCE, encoding="utf-8")
    df = prepare_predictions(df)
    validate_coverage(df)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    summary = grouped_summary(df, ["condition"])

    class_summary = grouped_summary(
        df, ["condition", "LABEL"]
    )

    seed_summary = grouped_summary(
        df, ["condition", "seed"]
    )

    summary.to_csv(
        OUTPUT / "condition_summary.csv", index=False
    )

    class_summary.to_csv(
        OUTPUT / "class_summary.csv", index=False
    )

    seed_summary.to_csv(
        OUTPUT / "seed_summary.csv", index=False
    )

    create_figures(df, summary, class_summary)

    print("\n=== EXPLORATORY MASKING SENSITIVITY ===")
    print(summary.to_string(index=False))

    print("\n=== CLASS-WISE SENSITIVITY ===")
    print(class_summary.to_string(index=False))

    print("\n=== SEED-WISE SENSITIVITY ===")
    print(seed_summary.to_string(index=False))

    print(f"\nValidated predictions: {len(df)}")
    print(f"Results saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
