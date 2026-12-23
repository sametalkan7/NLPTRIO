# Data Quality and Leakage Audit

This report checks exact, deterministic invariants over the committed 2,436-row dataset reconstruction and frozen fold assignments. It does not claim to detect semantic paraphrases or all forms of near-duplicate language.

## Result

**PASS** — no source-row, PET-group, normalized full-text, or PET-masked-context overlap was found across frozen train/dev/test partitions.

## Dataset checks

- Rows: 2436
- PET groups: 70
- Duplicate source IDs: 0
- Normalized exact-text duplicate groups: 0
- Normalized PET-masked-context duplicate groups: 0
- PET groups with both labels: 56
- PET groups with one observed label: 14
- PET groups assigned to multiple dataset topics: 1

## Frozen partition overlap

| fold | left_partition | right_partition | row_overlap | pet_overlap | normalized_text_overlap | masked_context_overlap |
|---|---|---|---|---|---|---|
| 0 | train | dev | 0 | 0 | 0 | 0 |
| 0 | train | test | 0 | 0 | 0 | 0 |
| 0 | dev | test | 0 | 0 | 0 | 0 |
| 1 | train | dev | 0 | 0 | 0 | 0 |
| 1 | train | test | 0 | 0 | 0 | 0 |
| 1 | dev | test | 0 | 0 | 0 | 0 |
| 2 | train | dev | 0 | 0 | 0 | 0 |
| 2 | train | test | 0 | 0 | 0 | 0 |
| 2 | dev | test | 0 | 0 | 0 | 0 |
| 3 | train | dev | 0 | 0 | 0 | 0 |
| 3 | train | test | 0 | 0 | 0 | 0 |
| 3 | dev | test | 0 | 0 | 0 | 0 |
| 4 | train | dev | 0 | 0 | 0 | 0 |
| 4 | train | test | 0 | 0 | 0 | 0 |
| 4 | dev | test | 0 | 0 | 0 | 0 |

## Metadata warning

The following PET groups occur under more than one dataset topic. This is not train/test leakage, but downstream topic-level summaries must not assume a one-to-one PET/topic mapping.

| PET | n_rows | n_categories | categories |
|---|---|---|---|
| göğüs | 91 | 2 | bodily functions \| physical/mental attributes |

## Scope and interpretation

- Text normalization uses Unicode NFKC, Turkish-aware lowercasing, and whitespace collapsing.
- Full-text comparison removes only the two PET boundary markers.
- Context comparison replaces the complete marked PET span with one `[MASK]` before normalization.
- A zero exact-overlap count does not rule out paraphrases, semantically similar sentences, or annotation dependence.
- Topic inconsistency is reported as metadata context, not automatically treated as an error.
