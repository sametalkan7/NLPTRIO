#!/usr/bin/env python3
"""Audit exact text leakage, partition overlap, markers, and PET metadata."""

import argparse
import hashlib
import json
import re
import unicodedata
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from NLPTRIO_error_analysis import load_predictions


BOUNDARY = "[PET_BOUNDARY]"
SPAN_PATTERN = re.compile(r"\[PET_BOUNDARY\](.*?)\[PET_BOUNDARY\]", re.DOTALL)
PARTITIONS = ("train", "dev", "test")
PARTITION_PAIRS = tuple(combinations(PARTITIONS, 2))
PARTITION_COLUMNS = {"fold", "partition", "row_index", "PET", "source_id"}


def normalize_text(text):
    normalized = unicodedata.normalize("NFKC", str(text))
    normalized = normalized.translate(str.maketrans({"I": "ı", "İ": "i"})).lower()
    return re.sub(r"\s+", " ", normalized).strip()


def normalized_original(text):
    text = str(text)
    if len(SPAN_PATTERN.findall(text)) != 1:
        raise ValueError("Expected exactly one marked PET span")
    return normalize_text(text.replace(BOUNDARY, ""))


def normalized_masked_context(text):
    replaced, count = SPAN_PATTERN.subn(" [MASK] ", str(text))
    if count != 1:
        raise ValueError("Expected exactly one marked PET span")
    return normalize_text(replaced)


def prepare_dataset(predictions_path):
    predictions = load_predictions(predictions_path)
    dataset = (
        predictions.loc[predictions["model"].eq("majority")]
        .sort_values("ROW_INDEX")
        .reset_index(drop=True)
        .copy()
    )
    if dataset["ROW_INDEX"].duplicated().any():
        raise ValueError("Dataset contains duplicate ROW_INDEX values")
    if dataset["ID"].duplicated().any():
        raise ValueError("Dataset contains duplicate source IDs")

    dataset["normalized_text"] = dataset["TEXT"].map(normalized_original)
    dataset["normalized_masked_context"] = dataset["TEXT"].map(
        normalized_masked_context
    )
    return dataset


def load_partitions(path, dataset):
    partitions = pd.read_csv(path)
    missing = PARTITION_COLUMNS - set(partitions.columns)
    if missing:
        raise ValueError(f"Partition file is missing columns: {sorted(missing)}")
    if set(partitions["partition"]) != set(PARTITIONS):
        raise ValueError(
            f"Expected partitions {list(PARTITIONS)}, got "
            f"{sorted(partitions['partition'].unique())}"
        )
    if set(partitions["fold"]) != set(range(5)):
        raise ValueError("Partition file must contain folds 0 through 4")

    metadata = dataset[
        ["ROW_INDEX", "normalized_text", "normalized_masked_context"]
    ]
    merged = partitions.merge(
        metadata,
        left_on="row_index",
        right_on="ROW_INDEX",
        how="left",
        validate="many_to_one",
    )
    if merged["ROW_INDEX"].isna().any():
        raise ValueError("Partition file references unknown dataset rows")
    return merged.drop(columns="ROW_INDEX")


def duplicate_groups(dataset):
    rows = []
    for kind, column in (
        ("normalized_full_text", "normalized_text"),
        ("normalized_masked_context", "normalized_masked_context"),
    ):
        for value, frame in dataset.groupby(column, sort=True):
            if len(frame) < 2:
                continue
            rows.append(
                {
                    "kind": kind,
                    "sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(),
                    "n_rows": int(len(frame)),
                    "n_pets": int(frame["PET"].nunique()),
                    "row_indexes": ",".join(map(str, sorted(frame["ROW_INDEX"]))),
                    "source_ids": ",".join(map(str, sorted(frame["ID"]))),
                    "pets": " | ".join(sorted(set(frame["PET"]))),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "kind",
            "sha256",
            "n_rows",
            "n_pets",
            "row_indexes",
            "source_ids",
            "pets",
        ],
    )


def pet_metadata(dataset):
    rows = []
    for pet, frame in dataset.groupby("PET", sort=True):
        categories = sorted(set(frame["CATEGORY"]))
        rows.append(
            {
                "PET": pet,
                "n_rows": int(len(frame)),
                "label_0": int(frame["LABEL"].eq(0).sum()),
                "label_1": int(frame["LABEL"].eq(1).sum()),
                "n_categories": len(categories),
                "categories": " | ".join(categories),
                "label_ambiguous": bool(frame["LABEL"].nunique() == 2),
                "multiple_topics": bool(len(categories) > 1),
            }
        )
    return pd.DataFrame(rows)


def partition_overlap(partitions):
    rows = []
    for fold in sorted(partitions["fold"].unique()):
        fold_frame = partitions.loc[partitions["fold"].eq(fold)]
        row_sets = {
            name: set(fold_frame.loc[fold_frame["partition"].eq(name), "row_index"])
            for name in PARTITIONS
        }
        if set.union(*row_sets.values()) != set(fold_frame["row_index"]):
            raise ValueError(f"Fold {fold} partition coverage is inconsistent")
        for left, right in PARTITION_PAIRS:
            left_frame = fold_frame.loc[fold_frame["partition"].eq(left)]
            right_frame = fold_frame.loc[fold_frame["partition"].eq(right)]
            rows.append(
                {
                    "fold": int(fold),
                    "left_partition": left,
                    "right_partition": right,
                    "row_overlap": len(row_sets[left] & row_sets[right]),
                    "pet_overlap": len(
                        set(left_frame["PET"]) & set(right_frame["PET"])
                    ),
                    "normalized_text_overlap": len(
                        set(left_frame["normalized_text"])
                        & set(right_frame["normalized_text"])
                    ),
                    "masked_context_overlap": len(
                        set(left_frame["normalized_masked_context"])
                        & set(right_frame["normalized_masked_context"])
                    ),
                }
            )
    return pd.DataFrame(rows)


def near_duplicate_pairs(dataset, partitions, similarity_threshold=0.80):
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(4, 6),
        min_df=2,
        sublinear_tf=True,
        dtype=np.float64,
    )
    matrix = vectorizer.fit_transform(dataset["normalized_masked_context"])
    neighbors = NearestNeighbors(metric="cosine", algorithm="brute").fit(matrix)
    distances, indexes = neighbors.radius_neighbors(
        matrix, radius=1.0 - similarity_threshold, sort_results=True
    )
    assignments = partitions.pivot(
        index="row_index", columns="fold", values="partition"
    )
    rows = []
    seen = set()
    for left_position, (row_distances, row_indexes) in enumerate(
        zip(distances, indexes)
    ):
        for distance, right_position in zip(row_distances, row_indexes):
            right_position = int(right_position)
            if left_position == right_position:
                continue
            left = dataset.iloc[left_position]
            right = dataset.iloc[right_position]
            if left["PET"] == right["PET"]:
                continue
            pair = tuple(sorted((int(left["ROW_INDEX"]), int(right["ROW_INDEX"]))))
            if pair in seen:
                continue
            seen.add(pair)
            first = dataset.set_index("ROW_INDEX").loc[pair[0]]
            second = dataset.set_index("ROW_INDEX").loc[pair[1]]
            separated = []
            test_boundary = []
            for fold in sorted(assignments.columns):
                first_partition = assignments.loc[pair[0], fold]
                second_partition = assignments.loc[pair[1], fold]
                if first_partition == second_partition:
                    continue
                description = f"{fold}:{first_partition}/{second_partition}"
                separated.append(description)
                if "test" in (first_partition, second_partition):
                    test_boundary.append(description)
            rows.append(
                {
                    "left_row_index": pair[0],
                    "right_row_index": pair[1],
                    "left_source_id": int(first["ID"]),
                    "right_source_id": int(second["ID"]),
                    "left_pet": first["PET"],
                    "right_pet": second["PET"],
                    "masked_context_similarity": round(1.0 - float(distance), 6),
                    "separated_folds": " | ".join(separated),
                    "test_boundary_folds": " | ".join(test_boundary),
                    "n_test_boundary_folds": len(test_boundary),
                }
            )
    columns = [
        "left_row_index",
        "right_row_index",
        "left_source_id",
        "right_source_id",
        "left_pet",
        "right_pet",
        "masked_context_similarity",
        "separated_folds",
        "test_boundary_folds",
        "n_test_boundary_folds",
    ]
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["masked_context_similarity", "left_row_index", "right_row_index"],
        ascending=[False, True, True],
    )


def build_audit(predictions_path, partitions_path):
    dataset = prepare_dataset(predictions_path)
    partitions = load_partitions(partitions_path, dataset)
    duplicates = duplicate_groups(dataset)
    pet_table = pet_metadata(dataset)
    overlaps = partition_overlap(partitions)
    near_duplicates = near_duplicate_pairs(dataset, partitions)

    exact_duplicates = duplicates.loc[
        duplicates["kind"].eq("normalized_full_text")
    ]
    context_duplicates = duplicates.loc[
        duplicates["kind"].eq("normalized_masked_context")
    ]
    overlap_columns = [
        "row_overlap",
        "pet_overlap",
        "normalized_text_overlap",
        "masked_context_overlap",
    ]
    hard_failures = {
        "duplicate_source_ids": int(dataset["ID"].duplicated().sum()),
        "exact_duplicate_groups": int(len(exact_duplicates)),
        "masked_context_duplicate_groups": int(len(context_duplicates)),
        "partition_overlap_total": int(overlaps[overlap_columns].to_numpy().sum()),
    }
    near_duplicate_test_pairs = int(
        near_duplicates["n_test_boundary_folds"].gt(0).sum()
    )
    summary = {
        "n_rows": int(len(dataset)),
        "n_pets": int(dataset["PET"].nunique()),
        "n_folds": int(partitions["fold"].nunique()),
        "partition_comparisons": int(len(overlaps)),
        **hard_failures,
        "cross_pet_exact_duplicate_groups": int(
            exact_duplicates["n_pets"].gt(1).sum()
        ),
        "cross_pet_masked_context_duplicate_groups": int(
            context_duplicates["n_pets"].gt(1).sum()
        ),
        "label_ambiguous_pets": int(pet_table["label_ambiguous"].sum()),
        "single_label_pets": int((~pet_table["label_ambiguous"]).sum()),
        "multiple_topic_pets": int(pet_table["multiple_topics"].sum()),
        "multiple_topic_pet_names": pet_table.loc[
            pet_table["multiple_topics"], "PET"
        ].tolist(),
        "near_duplicate_similarity_threshold": 0.80,
        "cross_pet_near_duplicate_pairs": int(len(near_duplicates)),
        "near_duplicate_pairs_crossing_test_boundary": near_duplicate_test_pairs,
        "near_duplicate_test_boundary_fold_instances": int(
            near_duplicates["n_test_boundary_folds"].sum()
        ),
        "passed": not any(hard_failures.values()),
        "status": (
            "pass_with_warnings"
            if not any(hard_failures.values()) and near_duplicate_test_pairs
            else ("pass" if not any(hard_failures.values()) else "fail")
        ),
    }
    return {
        "summary": summary,
        "duplicates": duplicates,
        "pet_metadata": pet_table,
        "partition_overlap": overlaps,
        "near_duplicates": near_duplicates,
    }


def markdown_table(frame, columns):
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for row in frame[columns].itertuples(index=False, name=None):
        values = [str(value).replace("|", r"\|") for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def render_markdown(audit):
    summary = audit["summary"]
    warnings = audit["pet_metadata"].loc[
        audit["pet_metadata"]["multiple_topics"]
    ]
    return f"""# Data Quality and Leakage Audit

This report checks exact, deterministic invariants over the committed 2,436-row dataset reconstruction and frozen fold assignments. It does not claim to detect semantic paraphrases or all forms of near-duplicate language.

## Result

**{summary['status'].replace('_', ' ').upper()}** — no exact source-row, PET-group, normalized full-text, or PET-masked-context overlap was found across frozen train/dev/test partitions. The heuristic near-duplicate scan flagged {summary['near_duplicate_pairs_crossing_test_boundary']} high-similarity cross-PET pairs that cross a held-out test boundary.

## Dataset checks

- Rows: {summary['n_rows']}
- PET groups: {summary['n_pets']}
- Duplicate source IDs: {summary['duplicate_source_ids']}
- Normalized exact-text duplicate groups: {summary['exact_duplicate_groups']}
- Normalized PET-masked-context duplicate groups: {summary['masked_context_duplicate_groups']}
- PET groups with both labels: {summary['label_ambiguous_pets']}
- PET groups with one observed label: {summary['single_label_pets']}
- PET groups assigned to multiple dataset topics: {summary['multiple_topic_pets']}

## Frozen partition overlap

{markdown_table(audit['partition_overlap'], ['fold', 'left_partition', 'right_partition', 'row_overlap', 'pet_overlap', 'normalized_text_overlap', 'masked_context_overlap'])}

## Heuristic near-duplicate warning

Character 4–6-gram TF-IDF cosine similarity over PET-masked contexts flagged the following cross-PET pairs at or above `{summary['near_duplicate_similarity_threshold']:.2f}`. These are review candidates, not automatically confirmed leakage.

{markdown_table(audit['near_duplicates'], ['left_row_index', 'right_row_index', 'left_pet', 'right_pet', 'masked_context_similarity', 'test_boundary_folds'])}

## Metadata warning

The following PET groups occur under more than one dataset topic. This is not train/test leakage, but downstream topic-level summaries must not assume a one-to-one PET/topic mapping.

{markdown_table(warnings, ['PET', 'n_rows', 'n_categories', 'categories'])}

## Scope and interpretation

- Text normalization uses Unicode NFKC, Turkish-aware lowercasing, and whitespace collapsing.
- Full-text comparison removes only the two PET boundary markers.
- Context comparison replaces the complete marked PET span with one `[MASK]` before normalization.
- A zero exact-overlap count does not rule out paraphrases, semantically similar sentences, or annotation dependence.
- Near-duplicate similarity is a deterministic heuristic; the threshold is not a statistical significance test.
- Topic inconsistency is reported as metadata context, not automatically treated as an error.
"""


def save_audit(audit, outdir, report_path):
    outdir = Path(outdir)
    report_path = Path(report_path)
    outdir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    (outdir / "summary.json").write_text(
        json.dumps(audit["summary"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    audit["duplicates"].to_csv(outdir / "duplicate_groups.csv", index=False)
    audit["pet_metadata"].to_csv(outdir / "pet_metadata.csv", index=False)
    audit["partition_overlap"].to_csv(
        outdir / "partition_overlap.csv", index=False
    )
    audit["near_duplicates"].to_csv(
        outdir / "near_duplicate_pairs.csv", index=False
    )
    report_path.write_text(render_markdown(audit), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", default="nlptrio_results/baseline_predictions.csv"
    )
    parser.add_argument(
        "--partitions", default="nlptrio_results/frozen_fold_partitions.csv"
    )
    parser.add_argument("--outdir", default="nlptrio_results/data_quality")
    parser.add_argument("--report", default="docs/data_quality_audit.md")
    args = parser.parse_args()

    audit = build_audit(args.predictions, args.partitions)
    save_audit(audit, args.outdir, args.report)
    print(
        f"Data quality audit {'passed' if audit['summary']['passed'] else 'failed'}; "
        f"wrote {args.outdir} and {args.report}."
    )
    if not audit["summary"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
