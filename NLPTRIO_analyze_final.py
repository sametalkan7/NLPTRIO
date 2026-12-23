#!/usr/bin/env python3
"""NLPTRIO Final Evaluation, Statistical Testing, Error Analysis & Figure Generator.

Reads measured outputs in --results (baseline_predictions.csv, berturk_full_runs.json,
berturk_predictions.csv, audit.json, frozen_fold_partitions.csv) and generates:
  - final_main_results.json / .csv  (dev + test scores, spreads, single-system 95% PET-CIs, compute)
  - final_paired_comparisons.json   (paired PET-cluster bootstrap across conditions & vs TF-IDF)
  - final_error_analysis.json       (>=30 BERTurk errors, categories, representative examples, baseline diff)
  - final_berturk_errors.csv        (all majority-vote held-out errors of the primary/best BERTurk model)
  - final_selected_30_errors.csv    (30 traceable held-out errors spanning all observed error categories)
  - per_pet_comparison.csv          (per-PET performance across TF-IDF, Standard, Uniform 30%, Ambiguity 30%)
  - final_figures/*.png             (high-DPI figures for Team13_Final.pdf)

Usage:
  python NLPTRIO_analyze_final.py --results nlptrio_results
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

CONDITION_LABELS = {
    "majority": "Majority class",
    "tfidf_logreg": "TF-IDF + LogReg",
    "standard": "BERTurk Standard (0%)",
    "uniform_15": "BERTurk Uniform 15%",
    "uniform": "BERTurk Uniform 30%",
    "ambiguity": "BERTurk Ambiguity-Aware 30%",
}

CONDITION_ORDER = ["majority", "tfidf_logreg", "standard", "uniform_15", "uniform", "ambiguity"]


def save_json(path: Path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)),
        encoding="utf-8",
    )


def compute_scores(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {
        "macro_f1": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
        "class_0_precision": float(p[0]),
        "class_0_recall": float(r[0]),
        "class_0_f1": float(f[0]),
        "class_1_precision": float(p[1]),
        "class_1_recall": float(r[1]),
        "class_1_f1": float(f[1]),
        "confusion_matrix_0_1": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def clean_text(t: str) -> str:
    return re.sub(r"\s+", " ", str(t)).strip()


def single_system_pet_bootstrap(df_by_seed: dict, pet_ids: list, iters: int = 2000, seed: int = 742):
    """95% PET-cluster bootstrap CI for one system (averaged over available seeds per draw)."""
    seeds = sorted(df_by_seed.keys())
    first = df_by_seed[seeds[0]]
    pet_rows = {pet: np.flatnonzero(first["PET"].values == pet) for pet in pet_ids}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(iters):
        sampled = rng.choice(pet_ids, size=len(pet_ids), replace=True)
        idx = np.concatenate([pet_rows[p] for p in sampled])
        vals = []
        for s in seeds:
            frame = df_by_seed[s]
            vals.append(f1_score(frame["LABEL"].values[idx], frame["pred"].values[idx], average="macro", labels=[0, 1], zero_division=0))
        draws.append(float(np.mean(vals)))
    ci = np.percentile(draws, [2.5, 97.5])
    return float(ci[0]), float(ci[1]), draws


def paired_pet_bootstrap_general(a_by_seed: dict, b_by_seed: dict, name_a: str, name_b: str, pet_ids: list, iters: int = 2000, seed: int = 7):
    """Paired PET-cluster bootstrap for (B - A). Supports multi-seed vs multi-seed or single-seed baseline vs multi-seed."""
    seeds_a = sorted(a_by_seed.keys())
    seeds_b = sorted(b_by_seed.keys())
    if seeds_a == seeds_b:
        pairs = [(s, a_by_seed[s], b_by_seed[s]) for s in seeds_a]
        seed_list = seeds_a
    elif len(seeds_a) == 1:
        a0 = a_by_seed[seeds_a[0]]
        pairs = [(s, a0, b_by_seed[s]) for s in seeds_b]
        seed_list = seeds_b
    else:
        common = sorted(set(seeds_a) & set(seeds_b))
        pairs = [(s, a_by_seed[s], b_by_seed[s]) for s in common]
        seed_list = common
    if not pairs:
        return None
    ref = pairs[0][1]
    for s, fa, fb in pairs:
        if not fa.index.equals(fb.index) or not np.array_equal(fa["LABEL"].values, fb["LABEL"].values):
            raise ValueError(f"Unaligned predictions for {name_a} vs {name_b} (seed {s})")
    pet_rows = {pet: np.flatnonzero(ref["PET"].values == pet) for pet in pet_ids}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(iters):
        sampled = rng.choice(pet_ids, size=len(pet_ids), replace=True)
        idx = np.concatenate([pet_rows[p] for p in sampled])
        diffs = []
        for _, fa, fb in pairs:
            y = fa["LABEL"].values[idx]
            f_a = f1_score(y, fa["pred"].values[idx], average="macro", labels=[0, 1], zero_division=0)
            f_b = f1_score(y, fb["pred"].values[idx], average="macro", labels=[0, 1], zero_division=0)
            diffs.append(f_b - f_a)
        draws.append(float(np.mean(diffs)))

    per_seed = {
        str(s): float(
            f1_score(fa["LABEL"].values, fb["pred"].values, average="macro", labels=[0, 1], zero_division=0)
            - f1_score(fa["LABEL"].values, fa["pred"].values, average="macro", labels=[0, 1], zero_division=0)
        )
        for s, fa, fb in pairs
    }
    obs = float(np.mean(list(per_seed.values())))
    ci = np.percentile(draws, [2.5, 97.5])
    return {
        "comparison": f"{name_b} minus {name_a}",
        "cond_a": name_a,
        "cond_b": name_b,
        "seeds": seed_list,
        "n_pets": len(pet_ids),
        "bootstrap_iterations": iters,
        "bootstrap_seed": seed,
        "per_seed_differences": per_seed,
        "observed_mean_seed_difference": obs,
        "ci95_lower": float(ci[0]),
        "ci95_upper": float(ci[1]),
        "interval_excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
        "interval_entirely_above_zero": bool(ci[0] > 0),
        "practical_gain_ge_0_02": bool(obs >= 0.02),
        "claim_supported": bool(obs >= 0.02 and ci[0] > 0),
        "p_value_two_sided_approx": float(2 * min(np.mean(np.array(draws) <= 0), np.mean(np.array(draws) >= 0))),
        "_draws": draws,
    }


def ensure_baseline_dev_scores(res_dir: Path, base_preds: pd.DataFrame):
    """Load baseline dev fold scores if saved, otherwise compute them from frozen_fold_partitions.csv."""
    dev_file = res_dir / "baseline_dev_folds.json"
    if dev_file.exists():
        rows = json.loads(dev_file.read_text(encoding="utf-8"))
        out = {}
        for m in ["majority", "tfidf_logreg"]:
            vals = [r["macro_f1"] for r in rows if r["model"] == m]
            out[m] = {"dev_mean_f1": float(np.mean(vals)), "dev_std_f1": float(np.std(vals)), "dev_fold_scores": vals}
        return out

    # Recompute exact baseline dev scores using the frozen fold partitions and TEXT from baseline_predictions.csv
    part_path = res_dir / "frozen_fold_partitions.csv"
    if not part_path.exists():
        return {}
    from sklearn.dummy import DummyClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    parts = pd.read_csv(part_path)
    meta = (
        base_preds.loc[base_preds["model"] == "tfidf_logreg", ["ROW_INDEX", "TEXT", "LABEL"]]
        .drop_duplicates("ROW_INDEX")
        .set_index("ROW_INDEX")
        .sort_index()
    )
    out_rows = []
    for f in sorted(parts["fold"].unique()):
        fp = parts[parts["fold"] == f]
        tr_idx = fp.loc[fp["partition"] == "train", "row_index"].to_numpy()
        va_idx = fp.loc[fp["partition"] == "dev", "row_index"].to_numpy()
        xtr = meta.loc[tr_idx, "TEXT"].astype(str).str.replace("[PET_BOUNDARY]", "", regex=False).tolist()
        xva = meta.loc[va_idx, "TEXT"].astype(str).str.replace("[PET_BOUNDARY]", "", regex=False).tolist()
        ytr = meta.loc[tr_idx, "LABEL"].to_numpy()
        yva = meta.loc[va_idx, "LABEL"].to_numpy()
        for name, clf in [
            ("majority", DummyClassifier(strategy="most_frequent")),
            (
                "tfidf_logreg",
                make_pipeline(
                    TfidfVectorizer(ngram_range=(1, 2), max_features=100000),
                    LogisticRegression(max_iter=2000, random_state=42),
                ),
            ),
        ]:
            clf.fit(xtr, ytr)
            pr = clf.predict(xva)
            out_rows.append({"fold": int(f), "model": name, "n_train": len(tr_idx), "n_dev": len(va_idx), **compute_scores(yva, pr)})
    save_json(dev_file, out_rows)
    out = {}
    for m in ["majority", "tfidf_logreg"]:
        vals = [r["macro_f1"] for r in out_rows if r["model"] == m]
        out[m] = {"dev_mean_f1": float(np.mean(vals)), "dev_std_f1": float(np.std(vals)), "dev_fold_scores": vals}
    return out


def make_figures(fig_dir: Path, main_rows: list, paired_with_draws: list, error_summary: dict):
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#C7D6E2",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#E6EEF4",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )

    NAVY = "#102C44"
    TEAL = "#008F85"
    AMBER = "#C78316"
    SLATE = "#60768A"
    CORAL = "#C04D52"
    BLUE = "#246A9E"

    # Figure 1: Main results bar chart with 95% PET-cluster CI
    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=300)
    labels = [r["display_name"] for r in main_rows]
    means = [r["test_oof_macro_f1_mean"] for r in main_rows]
    lows = [r["test_oof_macro_f1_mean"] - r["pet_cluster_ci95"][0] for r in main_rows]
    highs = [r["pet_cluster_ci95"][1] - r["test_oof_macro_f1_mean"] for r in main_rows]
    colors = []
    for r in main_rows:
        c = r["system"]
        if c in ("majority", "tfidf_logreg"):
            colors.append(SLATE)
        elif c == "standard":
            colors.append(NAVY)
        elif c == "uniform":
            colors.append(TEAL)
        elif c == "ambiguity":
            colors.append(AMBER)
        else:
            colors.append(BLUE)
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, means, xerr=[lows, highs], color=colors, height=0.58, capsize=4, error_kw={"elinewidth": 1.3, "ecolor": "#23384A"})
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10, color="#16344E", fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0.25, min(1.0, max(r["pet_cluster_ci95"][1] for r in main_rows) + 0.20))
    ax.set_xlabel("Pooled Out-of-Fold Held-Out Test Macro-F1 (with 95% PET-Cluster Bootstrap CI)", fontsize=10, color="#16344E")
    ax.set_title("Held-Out Unseen-PET Performance Across Baselines and BERTurk Conditions", fontsize=12, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="y", visible=False)
    for bar, r in zip(bars, main_rows):
        ci_hi = r["pet_cluster_ci95"][1]
        ax.text(
            ci_hi + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{r['test_oof_macro_f1_mean']:.4f}  [{r['pet_cluster_ci95'][0]:.3f}, {r['pet_cluster_ci95'][1]:.3f}]",
            va="center",
            ha="left",
            fontsize=9,
            color="#16344E",
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_main_results.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Paired PET-cluster bootstrap differences (BERTurk vs BERTurk)
    bert_pairs = [p for p in paired_with_draws if p["cond_a"] != "tfidf_logreg"]
    if bert_pairs:
        fig, ax = plt.subplots(figsize=(9.0, 4.1), dpi=300)
        p_labels = [
            f"{CONDITION_LABELS.get(p['cond_b'], p['cond_b']).replace('BERTurk ', '')}\nminus {CONDITION_LABELS.get(p['cond_a'], p['cond_a']).replace('BERTurk ', '')}"
            for p in bert_pairs
        ]
        y_pos = np.arange(len(bert_pairs))
        ax.axvline(0.0, color="#2C3E50", linewidth=1.3, linestyle="-", label="No difference (0.000)")
        ax.axvline(0.02, color=TEAL, linewidth=1.4, linestyle="--", label="Practical threshold (+0.020)")
        for idx, p in enumerate(bert_pairs):
            obs = p["observed_mean_seed_difference"]
            lo, hi = p["ci95_lower"], p["ci95_upper"]
            col = TEAL if p["claim_supported"] else (AMBER if p["interval_entirely_above_zero"] else CORAL)
            ax.errorbar(obs, idx, xerr=[[obs - lo], [hi - obs]], fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=5, markersize=8)
            ax.text(
                hi + 0.003,
                idx,
                f"{obs:+.4f}  [{lo:+.4f}, {hi:+.4f}]",
                va="center",
                ha="left",
                fontsize=9.0,
                color="#16344E",
                fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.9},
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(p_labels, fontsize=9.3, color="#16344E", fontweight="bold")
        ax.invert_yaxis()
        min_x = min(min(p["ci95_lower"] for p in bert_pairs) - 0.012, -0.025)
        max_x = max(max(p["ci95_upper"] for p in bert_pairs) + 0.042, 0.072)
        ax.set_xlim(min_x, max_x)
        ax.set_xlabel("Paired Difference in Held-Out Test Macro-F1 (95% PET-Cluster Bootstrap CI)", fontsize=9.6, color="#16344E")
        ax.set_title("Paired Controlled Comparisons Between Masking Strategies (3 Seeds, 70 PETs)", fontsize=11.0, fontweight="bold", color=NAVY, pad=26)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=True, facecolor="white", fontsize=8.8)
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig2_paired_deltas.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Figure 3: Ablation & Context Sensitivity (Unmasked Test F1 vs Masked-Test Diagnostic F1)
    bert_rows = [r for r in main_rows if r["system"] in ("standard", "uniform_15", "uniform", "ambiguity")]
    if bert_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=300)
        x = np.arange(len(bert_rows))
        short_names = [
            r["display_name"].replace("BERTurk ", "").replace("Ambiguity-Aware 30%", "Ambiguity\n30%").replace("Standard (0%)", "Standard\n(0%)").replace("Uniform 15%", "Uniform\n15%").replace("Uniform 30%", "Uniform\n30%")
            for r in bert_rows
        ]
        unmasked = [r["test_oof_macro_f1_mean"] for r in bert_rows]
        masked_diag = [r.get("masked_test_diagnostic_macro_f1_mean", 0.0) for r in bert_rows]
        w = 0.37
        b1 = ax1.bar(x - w / 2 - 0.01, unmasked, w, label="Unmasked Test (Primary)", color=NAVY)
        b2 = ax1.bar(x + w / 2 + 0.01, masked_diag, w, label="Test PET Masked (Diagnostic)", color=TEAL)
        ax1.set_xticks(x)
        ax1.set_xticklabels(short_names, fontsize=9, fontweight="bold", color="#16344E")
        ax1.set_ylim(0.55, 0.785)
        ax1.set_ylabel("Macro-F1", fontsize=9.5, color="#16344E")
        ax1.set_title("Unmasked vs. PET-Masked Test Performance", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)
        ax1.legend(loc="upper center", ncol=1, fontsize=8.4, frameon=True, facecolor="white")
        ax1.grid(axis="x", visible=False)
        for b in list(b1) + list(b2):
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#16344E")

        prob_shifts = [r.get("mean_abs_prob_change_mean", 0.0) for r in bert_rows]
        b3 = ax2.bar(x, prob_shifts, width=0.48, color=[NAVY, BLUE, TEAL, AMBER][: len(bert_rows)])
        ax2.set_xticks(x)
        ax2.set_xticklabels(short_names, fontsize=9, fontweight="bold", color="#16344E")
        ax2.set_ylim(0, max(prob_shifts) * 1.30 + 0.01)
        ax2.set_ylabel("Mean |Δ P(euphemistic)| when Test PET Masked", fontsize=9, color="#16344E")
        ax2.set_title("Target-Identity Sensitivity at Inference", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)
        ax2.grid(axis="x", visible=False)
        for b in b3:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.003, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#16344E")

        fig.tight_layout()
        fig.savefig(fig_dir / "fig3_ablation_context.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Figure 4: Error profile comparison — TF-IDF Baseline vs Final BERTurk
    focus = error_summary.get("focus_condition")
    if focus and "by_topic_comparison" in error_summary:
        topics_df = pd.DataFrame(error_summary["by_topic_comparison"]).sort_values("tfidf_errors", ascending=False)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.6]})

        # Left: FP vs FN counts
        comp_sys = ["TF-IDF\nBaseline", "BERTurk\nStandard", CONDITION_LABELS.get(focus, focus).replace("BERTurk ", "BERTurk\n")]
        if focus == "standard":
            comp_keys = ["tfidf_logreg", "standard"]
            comp_sys = ["TF-IDF\nBaseline", "BERTurk\nStandard"]
        else:
            comp_keys = ["tfidf_logreg", "standard", focus]
        fps = [error_summary["system_error_counts"][k]["false_positives"] for k in comp_keys]
        fns = [error_summary["system_error_counts"][k]["false_negatives"] for k in comp_keys]
        x = np.arange(len(comp_keys))
        w = 0.35
        b_fp = ax1.bar(x - w / 2, fps, w, label="False Positives (0→1)", color=CORAL)
        b_fn = ax1.bar(x + w / 2, fns, w, label="False Negatives (1→0)", color=AMBER)
        ax1.set_xticks(x)
        ax1.set_xticklabels(comp_sys, fontsize=8.8, fontweight="bold", color="#16344E")
        ax1.set_ylim(0, max(fps + fns) * 1.15)
        ax1.set_ylabel("Held-Out Test Errors (n / 2,436)", fontsize=9, color="#16344E")
        ax1.set_title("Error Balance: FP vs. FN", fontsize=10.5, fontweight="bold", color=NAVY)
        ax1.legend(fontsize=8.2, frameon=True)
        ax1.grid(axis="x", visible=False)
        for b in list(b_fp) + list(b_fn):
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 12, f"{int(b.get_height())}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#16344E")

        # Right: Errors by dataset topic (TF-IDF vs Focus BERTurk)
        y = np.arange(len(topics_df))
        h = 0.38
        ax2.barh(y - h / 2, topics_df["tfidf_errors"], h, label="TF-IDF Baseline", color=SLATE)
        ax2.barh(y + h / 2, topics_df["focus_errors"], h, label=CONDITION_LABELS.get(focus, focus), color=TEAL)
        ax2.set_yticks(y)
        ax2.set_yticklabels(topics_df["topic"].str.title(), fontsize=8.8, color="#16344E")
        ax2.invert_yaxis()
        ax2.set_xlabel("Total Held-Out Errors", fontsize=9, color="#16344E")
        ax2.set_title("Errors by Semantic Topic: Baseline vs. Final System", fontsize=10.5, fontweight="bold", color=NAVY)
        ax2.legend(fontsize=8.2, frameon=True)
        ax2.grid(axis="y", visible=False)

        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_error_comparison.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="nlptrio_results")
    args = parser.parse_args()
    res_dir = Path(args.results)

    base_preds = pd.read_csv(res_dir / "baseline_predictions.csv")
    base_summary = json.loads((res_dir / "baseline_summary.json").read_text(encoding="utf-8"))
    base_folds = json.loads((res_dir / "baseline_folds.json").read_text(encoding="utf-8"))
    bert_runs = json.loads((res_dir / "berturk_full_runs.json").read_text(encoding="utf-8"))
    bert_preds = pd.read_csv(res_dir / "berturk_predictions.csv")
    audit = json.loads((res_dir / "audit.json").read_text(encoding="utf-8"))

    # Master sentence metadata (ID, PET, CATEGORY, TEXT, LABEL) from baseline_predictions.csv
    meta_cols = ["ROW_INDEX", "PET", "CATEGORY", "TEXT", "LABEL"]
    if "ID" in base_preds.columns:
        meta_cols.insert(1, "ID")
    meta = (
        base_preds.loc[base_preds["model"] == "tfidf_logreg", meta_cols]
        .drop_duplicates("ROW_INDEX")
        .set_index("ROW_INDEX")
        .sort_index()
    )
    assert len(meta) == audit["total_rows"] == 2436, f"Expected 2436 rows, got {len(meta)}"
    pet_ids = sorted(meta["PET"].unique().tolist())

    # Baseline dev scores
    base_dev = ensure_baseline_dev_scores(res_dir, base_preds)

    # Index prediction frames by system -> seed
    sys_seed_frames = {}
    for m in ["majority", "tfidf_logreg"]:
        f = base_preds[base_preds["model"] == m].set_index("ROW_INDEX").sort_index().copy()
        f["pred"] = f["predicted_label"].astype(int)
        sys_seed_frames[m] = {0: f}

    bert_conds = [c for c in ["standard", "uniform_15", "uniform", "ambiguity"] if c in set(bert_preds["condition"].unique())]
    for c in bert_conds:
        sub = bert_preds[bert_preds["condition"] == c]
        sys_seed_frames[c] = {}
        for s, grp in sub.groupby("seed"):
            g = grp.set_index("ROW_INDEX").sort_index().copy()
            assert len(g) == len(meta), f"Incomplete OOF for {c} seed {s}: {len(g)}"
            sys_seed_frames[c][int(s)] = g

    # 1. Build Main Results Table (dev + test + spread + CI + compute)
    main_rows = []
    for sys_name in CONDITION_ORDER:
        if sys_name not in sys_seed_frames:
            continue
        seed_map = sys_seed_frames[sys_name]
        seeds = sorted(seed_map.keys())
        if sys_name in ("majority", "tfidf_logreg") and sys_name in base_summary and "pooled_95pct_pet_cluster_CI" in base_summary[sys_name]:
            ci_lo, ci_hi = [float(x) for x in base_summary[sys_name]["pooled_95pct_pet_cluster_CI"]]
        else:
            ci_lo, ci_hi, _ = single_system_pet_bootstrap(seed_map, pet_ids, iters=2000, seed=742)

        if sys_name in ("majority", "tfidf_logreg"):
            f0 = seed_map[0]
            sc = compute_scores(f0["LABEL"].values, f0["pred"].values)
            fold_vals = [r["macro_f1"] for r in base_folds if r["model"] == sys_name]
            dev_info = base_dev.get(sys_name, {})
            row = {
                "system": sys_name,
                "display_name": CONDITION_LABELS[sys_name],
                "n_seeds": 1,
                "n_runs": 5,
                "dev_macro_f1_mean": dev_info.get("dev_mean_f1"),
                "dev_macro_f1_std": dev_info.get("dev_std_f1"),
                "test_oof_macro_f1_mean": sc["macro_f1"],
                "test_oof_macro_f1_std_across_seeds": 0.0,
                "per_seed_oof_macro_f1": {"deterministic": sc["macro_f1"]},
                "test_fold_macro_f1_mean": float(np.mean(fold_vals)),
                "test_fold_macro_f1_std": float(np.std(fold_vals)),
                "pet_cluster_ci95": [ci_lo, ci_hi],
                "class_0_precision": sc["class_0_precision"],
                "class_0_recall": sc["class_0_recall"],
                "class_0_f1": sc["class_0_f1"],
                "class_1_precision": sc["class_1_precision"],
                "class_1_recall": sc["class_1_recall"],
                "class_1_f1": sc["class_1_f1"],
                "mean_confusion_matrix_0_1": sc["confusion_matrix_0_1"],
                "masked_test_diagnostic_macro_f1_mean": None,
                "mean_abs_prob_change_mean": None,
                "total_gpu_seconds": 0.0,
                "mean_run_seconds": 0.0,
                "peak_gpu_memory_gb": 0.0,
                "gpu_name": "CPU",
            }
            main_rows.append(row)
        else:
            c_runs = [r for r in bert_runs if r["condition"] == sys_name]
            dev_vals = [r["best_val_f1"] for r in c_runs]
            fold_test_vals = [r["macro_f1"] for r in c_runs]
            masked_diag_vals = [r["masked_test_diagnostic_macro_f1"] for r in c_runs if "masked_test_diagnostic_macro_f1" in r]
            prob_shift_vals = [r["mean_abs_prob_change_when_test_pet_masked"] for r in c_runs if "mean_abs_prob_change_when_test_pet_masked" in r]

            per_seed_scores = {}
            seed_metrics = []
            cms = []
            for s in seeds:
                fs = seed_map[s]
                sc = compute_scores(fs["LABEL"].values, fs["pred"].values)
                per_seed_scores[str(s)] = sc["macro_f1"]
                seed_metrics.append(sc)
                cms.append(np.array(sc["confusion_matrix_0_1"], dtype=float))

            # Also compute pooled OOF masked-test diagnostic macro-F1 across seeds
            masked_oof_per_seed = []
            for s in seeds:
                fs = seed_map[s]
                if "prob_euph_test_pet_masked" in fs.columns:
                    mpred = (fs["prob_euph_test_pet_masked"].values >= 0.5).astype(int)
                    masked_oof_per_seed.append(f1_score(fs["LABEL"].values, mpred, average="macro", labels=[0, 1], zero_division=0))

            row = {
                "system": sys_name,
                "display_name": CONDITION_LABELS[sys_name],
                "mask_fraction": c_runs[0].get("mask_fraction"),
                "n_seeds": len(seeds),
                "seeds": seeds,
                "n_runs": len(c_runs),
                "dev_macro_f1_mean": float(np.mean(dev_vals)),
                "dev_macro_f1_std": float(np.std(dev_vals)),
                "test_oof_macro_f1_mean": float(np.mean([m["macro_f1"] for m in seed_metrics])),
                "test_oof_macro_f1_std_across_seeds": float(np.std([m["macro_f1"] for m in seed_metrics])),
                "per_seed_oof_macro_f1": per_seed_scores,
                "test_fold_macro_f1_mean": float(np.mean(fold_test_vals)),
                "test_fold_macro_f1_std": float(np.std(fold_test_vals)),
                "pet_cluster_ci95": [ci_lo, ci_hi],
                "class_0_precision": float(np.mean([m["class_0_precision"] for m in seed_metrics])),
                "class_0_recall": float(np.mean([m["class_0_recall"] for m in seed_metrics])),
                "class_0_f1": float(np.mean([m["class_0_f1"] for m in seed_metrics])),
                "class_1_precision": float(np.mean([m["class_1_precision"] for m in seed_metrics])),
                "class_1_recall": float(np.mean([m["class_1_recall"] for m in seed_metrics])),
                "class_1_f1": float(np.mean([m["class_1_f1"] for m in seed_metrics])),
                "mean_confusion_matrix_0_1": np.mean(cms, axis=0).round(1).tolist(),
                "masked_test_diagnostic_macro_f1_mean": float(np.mean(masked_oof_per_seed)) if masked_oof_per_seed else (float(np.mean(masked_diag_vals)) if masked_diag_vals else None),
                "mean_abs_prob_change_mean": float(np.mean(prob_shift_vals)) if prob_shift_vals else None,
                "total_gpu_seconds": float(sum(r["elapsed_training_seconds"] for r in c_runs)),
                "mean_run_seconds": float(np.mean([r["elapsed_training_seconds"] for r in c_runs])),
                "peak_gpu_memory_gb": float(max(r["max_gpu_memory_gb"] or 0.0 for r in c_runs)),
                "gpu_name": c_runs[0].get("gpu_name", "unknown"),
                "best_epoch_distribution": {str(k): int(v) for k, v in pd.Series([r["best_epoch"] for r in c_runs]).value_counts().sort_index().items()},
            }
            main_rows.append(row)

    save_json(res_dir / "final_main_results.json", main_rows)
    pd.DataFrame(
        [
            {
                "system": r["system"],
                "display_name": r["display_name"],
                "dev_macro_f1": f"{r['dev_macro_f1_mean']:.4f} ± {r['dev_macro_f1_std']:.4f}" if r["dev_macro_f1_mean"] is not None else "N/A",
                "test_oof_macro_f1": f"{r['test_oof_macro_f1_mean']:.4f} ± {r['test_oof_macro_f1_std_across_seeds']:.4f}",
                "test_fold_macro_f1": f"{r['test_fold_macro_f1_mean']:.4f} ± {r['test_fold_macro_f1_std']:.4f}",
                "pet_ci95": f"[{r['pet_cluster_ci95'][0]:.4f}, {r['pet_cluster_ci95'][1]:.4f}]",
                "class0_recall": round(r["class_0_recall"], 4),
                "class1_recall": round(r["class_1_recall"], 4),
                "total_gpu_min": round(r["total_gpu_seconds"] / 60.0, 2),
            }
            for r in main_rows
        ]
    ).to_csv(res_dir / "final_main_results.csv", index=False)

    # 2. Paired PET-Cluster Bootstrap Comparisons
    pair_specs = [
        ("standard", "uniform"),
        ("standard", "ambiguity"),
        ("uniform", "ambiguity"),
        ("standard", "uniform_15"),
        ("uniform_15", "uniform"),
        ("tfidf_logreg", "standard"),
        ("tfidf_logreg", "uniform"),
        ("tfidf_logreg", "ambiguity"),
        ("tfidf_logreg", "uniform_15"),
    ]
    paired_with_draws = []
    paired_clean = []
    for ca, cb in pair_specs:
        if ca in sys_seed_frames and cb in sys_seed_frames:
            res = paired_pet_bootstrap_general(sys_seed_frames[ca], sys_seed_frames[cb], ca, cb, pet_ids, iters=2000, seed=7)
            if res is not None:
                paired_with_draws.append(res)
                paired_clean.append({k: v for k, v in res.items() if k != "_draws"})
    save_json(res_dir / "final_paired_comparisons.json", paired_clean)

    # 3. Final System Error Analysis (Majority-Vote Across 3 Seeds + Comparison vs TF-IDF & Standard)
    # Build unified row-level table
    combined = meta.copy()
    combined["tfidf_pred"] = sys_seed_frames["tfidf_logreg"][0]["pred"].astype(int)
    combined["fold"] = sys_seed_frames["tfidf_logreg"][0]["fold"].astype(int)
    pet_label_nunique = combined.groupby("PET")["LABEL"].transform("nunique")
    combined["pet_label_type"] = np.where(pet_label_nunique == 2, "dual_label_pet", "single_label_pet")

    system_error_counts = {}
    tf_wrong = combined["tfidf_pred"] != combined["LABEL"]
    system_error_counts["tfidf_logreg"] = {
        "total_errors": int(tf_wrong.sum()),
        "false_positives": int(((combined["LABEL"] == 0) & (combined["tfidf_pred"] == 1)).sum()),
        "false_negatives": int(((combined["LABEL"] == 1) & (combined["tfidf_pred"] == 0)).sum()),
        "mode": "deterministic_oof",
    }

    for c in bert_conds:
        seeds = sorted(sys_seed_frames[c].keys())
        pred_mat = np.column_stack([sys_seed_frames[c][s]["pred"].values for s in seeds])
        prob_mat = np.column_stack([sys_seed_frames[c][s]["prob_euph"].values for s in seeds])
        maj_pred = (pred_mat.sum(axis=1) > (len(seeds) / 2.0)).astype(int)
        seeds_wrong = (pred_mat != combined["LABEL"].values[:, None]).sum(axis=1)
        combined[f"{c}_pred"] = maj_pred
        combined[f"{c}_prob"] = prob_mat.mean(axis=1)
        combined[f"{c}_seeds_wrong"] = seeds_wrong
        system_error_counts[c] = {
            "total_errors": int((maj_pred != combined["LABEL"].values).sum()),
            "false_positives": int(((combined["LABEL"] == 0) & (maj_pred == 1)).sum()),
            "false_negatives": int(((combined["LABEL"] == 1) & (maj_pred == 0)).sum()),
            "unanimous_errors_all_seeds": int((seeds_wrong == len(seeds)).sum()),
            "mean_errors_per_seed": float(np.mean([(sys_seed_frames[c][s]["pred"].values != combined["LABEL"].values).sum() for s in seeds])),
            "majority_vote_macro_f1": float(f1_score(combined["LABEL"].values, maj_pred, average="macro", labels=[0, 1], zero_division=0)),
            "mode": f"majority_vote_{len(seeds)}_seeds",
        }

    # Select focus final system = best test_oof_macro_f1_mean among BERTurk conditions
    bert_main_rows = [r for r in main_rows if r["system"] in bert_conds]
    best_bert_row = max(bert_main_rows, key=lambda r: r["test_oof_macro_f1_mean"])
    focus_cond = best_bert_row["system"]
    # Also analyze primary comparison condition ('uniform') if different from focus
    focus_pred_col = f"{focus_cond}_pred"
    focus_wrong_mask = combined[focus_pred_col] != combined["LABEL"]
    focus_errors = combined.loc[focus_wrong_mask].copy()
    focus_errors["error_type"] = np.where(focus_errors["LABEL"] == 0, "false_positive", "false_negative")
    focus_errors["error_category"] = focus_errors["error_type"] + " / " + focus_errors["CATEGORY"].fillna("unknown").astype(str)
    focus_errors["baseline_was_wrong"] = focus_errors["tfidf_pred"] != focus_errors["LABEL"]
    if "standard" in bert_conds:
        focus_errors["standard_was_wrong"] = focus_errors["standard_pred"] != focus_errors["LABEL"]
    focus_errors = focus_errors.reset_index()
    focus_errors.to_csv(res_dir / "final_berturk_errors.csv", index=False)

    # Select >=30 traceable errors spanning every observed error_category (prioritize unanimous 3/3 errors & diversity)
    focus_sorted = focus_errors.sort_values([f"{focus_cond}_seeds_wrong", "error_category", "ROW_INDEX"], ascending=[False, True, True])
    # Take 1 representative per observed category first, then fill to 30 proportionally from largest categories
    reps = focus_sorted.groupby("error_category", sort=False).head(1)
    remaining = focus_sorted.loc[~focus_sorted.index.isin(reps.index)]
    need = max(0, 30 - len(reps))
    selected_30 = pd.concat([reps, remaining.head(need)], ignore_index=False).head(max(30, len(reps)))
    selected_30.to_csv(res_dir / "final_selected_30_errors.csv", index=False)

    # Topic comparison table (TF-IDF vs Focus BERTurk)
    by_topic = []
    for topic, grp in combined.groupby("CATEGORY"):
        tf_e = int((grp["tfidf_pred"] != grp["LABEL"]).sum())
        fc_e = int((grp[focus_pred_col] != grp["LABEL"]).sum())
        st_e = int((grp["standard_pred"] != grp["LABEL"]).sum()) if "standard" in bert_conds else None
        by_topic.append(
            {
                "topic": str(topic),
                "total_sentences": int(len(grp)),
                "tfidf_errors": tf_e,
                "standard_errors": st_e,
                "focus_errors": fc_e,
                "net_reduction_vs_tfidf": tf_e - fc_e,
                "pct_reduction_vs_tfidf": round(100.0 * (tf_e - fc_e) / max(tf_e, 1), 1),
            }
        )

    # Transition counts: Baseline vs Focus BERTurk, and Standard vs Uniform 30%
    tf_correct = combined["tfidf_pred"] == combined["LABEL"]
    fc_correct = combined[focus_pred_col] == combined["LABEL"]
    transitions_vs_tfidf = {
        "both_correct": int((tf_correct & fc_correct).sum()),
        "fixed_by_final_berturk": int((~tf_correct & fc_correct).sum()),
        "broken_by_final_berturk": int((tf_correct & ~fc_correct).sum()),
        "both_wrong": int((~tf_correct & ~fc_correct).sum()),
    }

    transitions_std_vs_uni = None
    if "standard" in bert_conds and "uniform" in bert_conds:
        st_c = combined["standard_pred"] == combined["LABEL"]
        un_c = combined["uniform_pred"] == combined["LABEL"]
        transitions_std_vs_uni = {
            "both_correct": int((st_c & un_c).sum()),
            "fixed_by_uniform_30": int((~st_c & un_c).sum()),
            "broken_by_uniform_30": int((st_c & ~un_c).sum()),
            "both_wrong": int((~st_c & ~un_c).sum()),
        }

    # Per-PET performance comparison
    per_pet_rows = []
    for pet, grp in combined.groupby("PET"):
        row = {
            "PET": pet,
            "CATEGORY": str(grp["CATEGORY"].iloc[0]),
            "n_sentences": int(len(grp)),
            "n_label_0": int((grp["LABEL"] == 0).sum()),
            "n_label_1": int((grp["LABEL"] == 1).sum()),
            "dual_label": bool(grp["LABEL"].nunique() == 2),
            "tfidf_acc": float((grp["tfidf_pred"] == grp["LABEL"]).mean()),
        }
        for c in bert_conds:
            row[f"{c}_acc"] = float((grp[f"{c}_pred"] == grp["LABEL"]).mean())
        if "standard" in bert_conds and "uniform" in bert_conds:
            row["uniform_minus_standard_acc"] = row["uniform_acc"] - row["standard_acc"]
        per_pet_rows.append(row)
    per_pet_df = pd.DataFrame(per_pet_rows).sort_values("n_sentences", ascending=False)
    per_pet_df.to_csv(res_dir / "per_pet_comparison.csv", index=False)

    # Category summary with 1 representative example per observed category
    cat_examples = []
    for cat, cnt in focus_errors["error_category"].value_counts().items():
        ex = focus_sorted.loc[focus_sorted["error_category"] == cat].iloc[0]
        cat_examples.append(
            {
                "error_category": str(cat),
                "count": int(cnt),
                "source_id": int(ex["ID"]) if "ID" in ex and pd.notna(ex["ID"]) else int(ex["ROW_INDEX"]),
                "pet": str(ex["PET"]),
                "gold_label": int(ex["LABEL"]),
                "predicted_label": int(ex[focus_pred_col]),
                "tfidf_pred": int(ex["tfidf_pred"]),
                "seeds_wrong": int(ex[f"{focus_cond}_seeds_wrong"]),
                "fold": int(ex["fold"]),
                "text": clean_text(ex["TEXT"]),
            }
        )

    # Dual-label vs Single-label PET error breakdown
    pet_type_errors = {}
    for ptype, grp in combined.groupby("pet_label_type"):
        pet_type_errors[str(ptype)] = {
            "n_sentences": int(len(grp)),
            "tfidf_error_rate": round(float((grp["tfidf_pred"] != grp["LABEL"]).mean()), 4),
            "focus_error_rate": round(float((grp[focus_pred_col] != grp["LABEL"]).mean()), 4),
            "focus_errors": int((grp[focus_pred_col] != grp["LABEL"]).sum()),
        }

    error_summary = {
        "focus_condition": focus_cond,
        "focus_display_name": CONDITION_LABELS[focus_cond],
        "system_error_counts": system_error_counts,
        "focus_total_errors": int(len(focus_errors)),
        "focus_false_positives": int((focus_errors["error_type"] == "false_positive").sum()),
        "focus_false_negatives": int((focus_errors["error_type"] == "false_negative").sum()),
        "selected_30_count": int(len(selected_30)),
        "category_counts_and_examples": cat_examples,
        "by_topic_comparison": by_topic,
        "transitions_vs_tfidf": transitions_vs_tfidf,
        "transitions_standard_vs_uniform": transitions_std_vs_uni,
        "pet_label_type_breakdown": pet_type_errors,
        "hardest_pets_for_focus": per_pet_df.sort_values(f"{focus_cond}_acc").head(8)[["PET", "CATEGORY", "n_sentences", "dual_label", "tfidf_acc", f"{focus_cond}_acc"]].to_dict(orient="records"),
    }
    save_json(res_dir / "final_error_analysis.json", error_summary)

    # 4. Generate publication figures
    make_figures(res_dir / "final_figures", main_rows, paired_with_draws, error_summary)

    print("=== FINAL ANALYSIS COMPLETE ===")
    print(f"Best BERTurk condition (test OOF mean): {focus_cond} ({best_bert_row['test_oof_macro_f1_mean']:.4f})")
    for p in paired_clean:
        print(f"  {p['comparison']:32s}: delta={p['observed_mean_seed_difference']:+.4f}  95% CI=[{p['ci95_lower']:+.4f}, {p['ci95_upper']:+.4f}]  supported={p['claim_supported']}")
    print(f"Focus BERTurk errors (majority vote): {len(focus_errors)} (FP={error_summary['focus_false_positives']}, FN={error_summary['focus_false_negatives']}) vs TF-IDF 970 (FP=942, FN=28)")


if __name__ == "__main__":
    main()
