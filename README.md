# NLPTRIO — Reducing Lexical Reliance in Turkish Euphemism Detection

**CSE 484 · Fall 2026 · Team 13 — Final Study (December 2026)**
**Team:** Gabil Rahimli *(Research Lead)* · Mustafa Başaran · Samet Alkan

This study investigates whether replacing potentially euphemistic terms (PETs) with a single `[MASK]` token in **30% of fine-tuning sentences** improves BERTurk (`dbmdz/bert-base-turkish-cased`) generalization to **held-out Turkish PET groups** never seen during training.

**Primary Research Question:** *Does 30% uniform whole-PET masking improve held-out PET-disjoint macro-F1 relative to standard BERTurk fine-tuning?*
**Pre-Registered Decision Criterion:** Claiming supported improvement requires **BOTH** an average held-out test gain `≥ +0.020` macro-F1 **AND** a paired 95% PET-cluster bootstrap confidence interval entirely above zero.

---

## Final Held-Out Test Results (5-Fold PET-Disjoint OOF, 2,436 Sentences, 70 PETs)

All four BERTurk conditions were evaluated across **5 frozen PET-disjoint folds × 3 seeds (`42, 123, 2026`) = 60 runs** on an **NVIDIA A100-SXM4-40GB** GPU (`30.1 min` total raw GPU time; peak `2.11 GiB` VRAM). Validation and test inputs always remain unmasked.

| System | Dev Macro-F1 (Mean ± SD) | Test OOF Macro-F1 (Mean ± Seed SD) | Fold Macro-F1 (Mean ± SD) | 95% PET-Cluster CI | Literal (0) Recall | Euphemistic (1) Recall | Masked-Test Diag. F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority class | 0.3864 ± 0.0186 | 0.3743 | 0.3731 ± 0.0211 | [0.3544, 0.3950] | 0.0% | 100.0% | — |
| TF-IDF (1–2g) + LogReg | 0.4185 ± 0.0112 | 0.4087 | 0.4094 ± 0.0400 | [0.3846, 0.4347] | 3.8% | 98.1% | — |
| BERTurk Standard (0%) | 0.6909 ± 0.0535 | 0.6913 ± 0.0076 | 0.6841 ± 0.0307 | [0.6474, 0.7288] | 64.0% | 74.4% | 0.6814 |
| BERTurk Uniform 15% | 0.6958 ± 0.0461 | 0.6910 ± 0.0080 | 0.6802 ± 0.0351 | [0.6500, 0.7273] | 64.4% | 74.0% | 0.6906 |
| **BERTurk Uniform 30%** | 0.6929 ± 0.0394 | **0.7029 ± 0.0049** | **0.6938 ± 0.0281** | **[0.6619, 0.7405]** | 64.4% | **76.2%** | 0.6921 |
| BERTurk Ambiguity-Aware 30% | 0.6863 ± 0.0419 | 0.7001 ± 0.0063 | 0.6884 ± 0.0261 | [0.6606, 0.7356] | **67.2%** | 73.3% | **0.6949** |

### Paired PET-Cluster Bootstrap Verdict (2,000 Draws, 70 PET Clusters, 3 Seeds)

| Comparison | Observed Δ Macro-F1 | 95% PET-Cluster CI | Supported (`≥+0.020` & CI > 0)? |
|---|---:|---:|:---:|
| **Uniform 30% − Standard (Primary RQ)** | **+0.0116** | **[-0.0062, +0.0302]** | **No** |
| Ambiguity-Aware 30% − Standard | +0.0088 | [-0.0119, +0.0348] | No |
| Ambiguity-Aware 30% − Uniform 30% | -0.0028 | [-0.0172, +0.0145] | No |
| Uniform 15% − Standard | -0.0003 | [-0.0177, +0.0179] | No |
| Uniform 30% − Uniform 15% | +0.0119 | [-0.0010, +0.0247] | No |
| **BERTurk Standard − TF-IDF Baseline** | **+0.2826** | **[+0.2397, +0.3195]** | **Yes** |
| **BERTurk Uniform 30% − TF-IDF Baseline** | **+0.2942** | **[+0.2523, +0.3313]** | **Yes** |

**Key Takeaways:**
1. **Huge contextual gain over lexical baselines:** All four BERTurk conditions beat TF-IDF by `+0.282` to `+0.294` macro-F1 (CI entirely above zero) and cut held-out errors from **970 (942 FP / 28 FN)** down to **671 (342 FP / 329 FN)** under 3-seed majority vote (`BERTurk Uniform 30%`).
2. **Honest "NO" answer to the primary masking RQ:** Although `Uniform 30%` achieves the highest mean macro-F1 (`0.7029`, winning seeds `42` and `123` by `+0.0186` and `+0.0201`), its paired mean gain (`+0.0116`, CI `[-0.0062, +0.0302]`) both falls below `+0.020` and includes zero.
3. **Ablations & lexical-reliance diagnostic:** Training-time masking slightly and monotonically reduces inference probability shift when test PETs are masked (`Mean |ΔP|`: `0.104 → 0.101 → 0.099 → 0.098`, descriptive diagnostic) and raises masked-test diagnostic F1 (`0.6814 → 0.6949`). Meanwhile, the Fold-0 dev pilot advantage of `Ambiguity-Aware 30%` over `Uniform 30%` (`+0.0212` dev) does not persist across all 5 held-out test folds (`-0.0028` test).

---

## Reproducibility (One-Command Reproduction)

### 1. Recompute the Main Results Table, Paired Bootstrap CIs, ≥30-Error Analysis & Figures (from saved predictions)

```bash
python -m pip install -r requirements.txt
python NLPTRIO_analyze_final.py --results nlptrio_results
```

### 2. Run Full 60-Run GPU Training From Scratch (Colab A100 / CUDA GPU)

Use [`NLPTRIO_Final_Colab.ipynb`](NLPTRIO_Final_Colab.ipynb) or run:

```bash
python NLPTRIO_experiments.py --phase full --conditions standard,uniform,ambiguity,uniform_15 --seeds 42,123,2026 --epochs 3 --batch-size 8 --max-length 256 --outdir nlptrio_results
```

### 3. Rebuild Final Presentation Slides (`Team13_Final.pptx` & `Team13_Final.pdf`)

```bash
python NLPTRIO_build_final_slides.py --results nlptrio_results --output Team13_Final.pptx
```

### 4. Validate Code, Checksums, Audits & Unit Tests (Offline)

```bash
python -m py_compile NLPTRIO_experiments.py NLPTRIO_build_submission.py NLPTRIO_error_analysis.py NLPTRIO_data_quality.py NLPTRIO_analyze_final.py NLPTRIO_build_final_slides.py
python scripts/sync_colab.py --check
python scripts/results_manifest.py
python -m unittest discover -s tests -v
```

These offline checks validate input handling, deterministic PET-grouped splitting, masking selection, metrics, paired bootstrap alignment, out-of-fold coverage across both baseline and final 60-run predictions, SHA-256 result checksums, notebook synchronization, baseline error analysis, and data quality / leakage audits. GitHub Actions runs the same suite on Python 3.10 and 3.12 for every push and pull request.

### 5. Regenerate Deterministic Baseline Error Analysis & Data Quality / Leakage Audits

```bash
python NLPTRIO_error_analysis.py
python NLPTRIO_data_quality.py
```

- `NLPTRIO_error_analysis.py` derives category and PET summaries, the 65 majority/TF-IDF prediction changes, and the selected-error audit under `nlptrio_results/error_analysis/` and `docs/baseline_error_analysis.md`.
- `NLPTRIO_data_quality.py` applies Unicode NFKC, Turkish-aware lowercasing, and whitespace normalization before checking all 15 frozen partition pairs for row, PET, exact-text, and PET-masked-context overlap (all `0`), plus a deterministic character 4–6-gram TF-IDF cosine heuristic (`≥ 0.80`) flagging 2 high-similarity cross-PET review candidates crossing held-out test boundaries in folds 2 and 3 (`docs/data_quality_audit.md` and `nlptrio_results/data_quality/`).

---

## Dataset & Frozen Protocol

- **Source:** [Turkish Potentially Euphemistic Terms](https://huggingface.co/datasets/hasancanbiyik/turkish-potentially-euphemistic-terms) (Biyik et al., 2024; 2026), Turkish, **CC BY 4.0**.
- **Size:** **2,436** sentences, **70** PET groups (56 dual-label, 14 single-label), **979** literal (`0`) / **1,457** euphemistic (`1`), 0 duplicate IDs.
- **Frozen partitions:** [`nlptrio_results/frozen_fold_partitions.csv`](nlptrio_results/frozen_fold_partitions.csv) (`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`; dev `GroupShuffleSplit(test_size=0.14, random_state=100+fold)`). Zero PET, row, exact-text, or masked-context overlap across train/dev/test within any fold.
- **Dataset SHA-256:** `81c30d082919c6798e3139f2430bcd235fa2cfa4138b11478da0bd94c05f02bd` (logged in [`nlptrio_results/environment_full.json`](nlptrio_results/environment_full.json)).

---

## Repository Contents

- `NLPTRIO_experiments.py`: dataset audit, frozen PET-grouped splits, baselines, and resumable multi-seed BERTurk training (`standard`, `uniform_15`, `uniform`, `ambiguity`).
- `NLPTRIO_analyze_final.py`: full dev/test aggregation, single-system and paired PET-cluster bootstrap CIs, BERTurk-vs-baseline error analysis, and high-DPI figure generation.
- `NLPTRIO_build_final_slides.py`: builds `Team13_Final.pptx` and `Team13_Final.pdf` (12 presentation slides + 6 graded appendix slides A1–A6) directly from measured JSON/CSV outputs.
- `NLPTRIO_error_analysis.py` & `docs/baseline_error_analysis.md`: deterministic baseline category, PET, model-disagreement, and selected-sample analysis.
- `NLPTRIO_data_quality.py` & `docs/data_quality_audit.md`: exact duplicate, masked-context, heuristic near-duplicate, partition leakage, and PET metadata audit.
- `NLPTRIO_Final_Colab.ipynb` & `NLPTRIO_Colab.ipynb`: Google Colab execution notebooks (`scripts/sync_colab.py` keeps embedded scripts synchronized).
- `NLPTRIO_build_submission.py`: mid-project presentation builder.
- `Team13_Final.pdf` / `Team13_Final.pptx`: final presentation and graded appendix slides.
- `nlptrio_results/`: frozen splits, baseline logs, mid-project Fold-0 pilot (`berturk_runs.json`), final 60-run logs (`berturk_full_runs.json`, `berturk_predictions.csv`), main results, paired bootstrap CIs, error exports (`final_selected_30_errors.csv`, `final_berturk_errors.csv`, `per_pet_comparison.csv`), `error_analysis/`, `data_quality/`, `final_figures/`, and `manifest.sha256` checksums.
- `scripts/results_manifest.py` & `.github/workflows/integrity-checks.yml`: SHA-256 artifact checksum verifier and automated Python 3.10/3.12 CI workflow.
- `tests/`: offline `unittest` suite covering experiment core, PET-group leakage, baseline & final 60-run results integrity, error analysis, data quality audit, notebook sync, manifest verification, and slide generation.

---

## Team Contributions & AI-Use Disclosure

- **Gabil Rahimli (Research Lead):** method design, baselines, BERTurk fine-tuning protocol, mask-ratio & ambiguity-aware ablation lead, compute logs, literature positioning.
- **Mustafa Başaran:** dataset audit, preprocessing, frozen PET-grouped partitions, leakage validation tests, final Colab A100 execution & slide pipeline.
- **Samet Alkan:** paired PET-cluster bootstrap evaluation, baseline & final ≥30-error audits, per-PET analysis, CI/manifest integrity hardening, deterministic data quality & near-duplicate audit, repository coordination & review.

**AI-Use Disclosure:** ChatGPT (brainstorming, initial code scaffolding, English editing), Claude (literature checks, design & layout critique), OpenAI Codex (CI/test hardening, deterministic error-analysis & data-quality audit pipelines), and Google Antigravity / Gemini (final experiment/resume pipeline upgrade, Colab automation, statistical analysis/figure generation, slide scripting & integration audit). All reported metrics, intervals, error counts, and examples were produced directly by running our scripts on the dataset and verified by the team.

## Supplementary Exploratory Sensitivity Analysis

The supplementary analysis extends the original lexical-reliance
diagnostic with prediction flip rates, probability shift distributions,
class-wise sensitivity, correctness transitions, and seed-level results.

Run:

```bash
python NLPTRIO_sensitivity_analysis.py
```

See [Research Findings](docs/research_findings.md) for the scientific
interpretation and limitations.

Results and figures are stored in
`nlptrio_results/sensitivity_analysis/`.

Contribution: Gabil Rahimli (Research Lead).

AI assistance: ChatGPT supported the supplementary analysis code,
unit-test drafting, and scientific documentation. Results were
generated by executing the analysis on the existing predictions.
