# Baseline Error Analysis

This report is generated deterministically from the committed out-of-fold predictions. It is descriptive: category and PET associations do **not** establish why a model failed.

## Main findings

- TF-IDF macro-F1 is `0.4087`, compared with `0.3743` for the majority baseline.
- TF-IDF changes only **65 / 2436** majority decisions.
- Those changes fix **37** examples and break **28**, for a net reduction of **9** errors.
- TF-IDF macro-F1 is higher in **5 / 5** grouped folds; the fold deltas range from `0.0130` to `0.0675`.
- PET error counts decrease for **12** groups, stay unchanged for **47**, and increase for **11**.
- TF-IDF still makes **970** errors: 942 false positives and 28 false negatives.
- The manually selected 30-row audit covers `3.09%` of TF-IDF errors and is not a representative performance estimate.

## Model summary

| model | n_examples | n_pets | macro_f1 | errors | false_positives | false_negatives |
|---|---|---|---|---|---|---|
| majority | 2436 | 70 | 0.3743 | 979 | 979 | 0 |
| tfidf_logreg | 2436 | 70 | 0.4087 | 970 | 942 | 28 |

## Fold comparison

| fold | majority_macro_f1 | tfidf_logreg_macro_f1 | macro_f1_delta_tfidf_minus_majority | majority_errors | tfidf_logreg_errors | error_delta_tfidf_minus_majority |
|---|---|---|---|---|---|---|
| 0 | 0.3375 | 0.3505 | 0.0130 | 235 | 233 | -2 |
| 1 | 0.3880 | 0.4316 | 0.0436 | 175 | 171 | -4 |
| 2 | 0.3998 | 0.4672 | 0.0675 | 175 | 177 | 2 |
| 3 | 0.3683 | 0.3837 | 0.0154 | 221 | 222 | 1 |
| 4 | 0.3722 | 0.4139 | 0.0416 | 173 | 167 | -6 |

## Majority vs TF-IDF outcomes

| Outcome | Examples |
|---|---:|
| Both correct | 1429 |
| Both wrong | 942 |
| TF-IDF only correct | 37 |
| Majority only correct | 28 |

## TF-IDF errors by dataset topic

| category | n_examples | n_pets | label_0 | label_1 | macro_f1 | errors | false_positives | false_negatives |
|---|---|---|---|---|---|---|---|---|
| death | 750 | 21 | 289 | 461 | 0.4006 | 292 | 282 | 10 |
| bodily functions | 567 | 16 | 269 | 298 | 0.4050 | 258 | 252 | 6 |
| physical/mental attributes | 285 | 10 | 117 | 168 | 0.4246 | 111 | 111 | 0 |
| misc. | 198 | 5 | 85 | 113 | 0.3613 | 86 | 85 | 1 |
| sexual activity | 272 | 8 | 80 | 192 | 0.4214 | 83 | 79 | 4 |
| employment/finances | 205 | 7 | 76 | 129 | 0.4383 | 77 | 71 | 6 |
| substances | 83 | 1 | 40 | 43 | 0.3684 | 39 | 39 | 0 |
| illness | 65 | 2 | 17 | 48 | 0.4248 | 17 | 17 | 0 |
| politics | 11 | 1 | 6 | 5 | 0.2667 | 7 | 6 | 1 |

## PET groups with fewer errors than majority

| PET | category | n_examples | majority_errors | tfidf_logreg_errors | error_delta_tfidf_minus_majority |
|---|---|---|---|---|---|
| aybaşı | bodily functions | 106 | 53 | 50 | -3 |
| beklemek | bodily functions | 56 | 40 | 37 | -3 |
| iki canlı | bodily functions | 51 | 22 | 19 | -3 |
| saf | physical/mental attributes | 42 | 28 | 25 | -3 |
| göğüs | bodily functions | physical/mental attributes | 91 | 41 | 39 | -2 |
| ihtiyacını karşılamak | bodily functions | 5 | 5 | 3 | -2 |
| muayyen günü | bodily functions | 85 | 39 | 37 | -2 |
| engelli | physical/mental attributes | 43 | 10 | 9 | -1 |
| fiş çekmek | death | 25 | 14 | 13 | -1 |
| madde | substances | 83 | 40 | 39 | -1 |

## PET groups with more errors than majority

| PET | category | n_examples | majority_errors | tfidf_logreg_errors | error_delta_tfidf_minus_majority |
|---|---|---|---|---|---|
| hayata veda etmek | death | 57 | 25 | 28 | 3 |
| yoksul | employment/finances | 42 | 2 | 4 | 2 |
| abdest bozmak | bodily functions | 52 | 24 | 25 | 1 |
| birlikte olmak | sexual activity | 86 | 42 | 43 | 1 |
| gelişmekte olan ülke | politics | 11 | 6 | 7 | 1 |
| hayat kadını | sexual activity | 40 | 0 | 1 | 1 |
| ihtiyaç gidermek | bodily functions | 23 | 15 | 16 | 1 |
| kaybetmek | death | 80 | 40 | 41 | 1 |
| kurban gitmek | death | 54 | 27 | 28 | 1 |
| seks işçisi | sexual activity | 40 | 0 | 1 | 1 |

## Selected 30-row audit

- Unique source rows: 30
- False positives: 21
- False negatives: 9
- Coverage of all false positives: 2.23%
- Coverage of all false negatives: 32.14%
- False-negative share: 30.00% in the selected set vs 2.89% among all TF-IDF errors (10.39× enrichment)
- Topic counts: {"bodily functions": 6, "death": 7, "employment/finances": 3, "illness": 2, "misc.": 4, "physical/mental attributes": 4, "politics": 2, "substances": 2}
- Error topics absent from the selected set: sexual activity

## Interpretation guardrails

- The dataset topic is metadata, not a verified causal error explanation.
- Per-PET scores can be unstable for small groups and must be read with `n_examples` and label counts.
- Fold-to-fold consistency is descriptive here; it does not replace the planned paired PET-cluster inference for the BERTurk comparison.
- The selected 30 rows are a curated inspection set, not a random sample; false negatives are intentionally overrepresented.
- BERTurk pilot validation values and these baseline out-of-fold test values use different evaluation stages and must not be compared as if they were one controlled test.
