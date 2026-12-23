# Exploratory Lexical Sensitivity Analysis

## Objective

This analysis extends the original study by measuring prediction
stability under inference-time PET masking.

It uses the existing 29,232 out-of-fold predictions across four
BERTurk conditions and three seeds. No models were retrained,
and the frozen evaluation protocol remains unchanged.

## Prediction Stability

| Condition | Flip Rate | Mean Absolute Shift | Median Shift |
|---|---:|---:|---:|
| Standard | 11.56% | 0.1038 | 0.0332 |
| Uniform 15% | 11.08% | 0.0990 | 0.0336 |
| Uniform 30% | 11.26% | 0.0974 | 0.0326 |
| Ambiguity-Aware 30% | 10.70% | 0.0964 | 0.0306 |

Ambiguity-aware masking exhibits the lowest observed prediction
flip rate, approximately 0.86 percentage points below standard
fine-tuning.

This represents a descriptive relative reduction of approximately
7.46%, not a statistically established improvement.

## Correctness Transitions

| Condition | Correct to Incorrect | Incorrect to Correct |
|---|---:|---:|
| Standard | 463 | 382 |
| Uniform 15% | 403 | 407 |
| Uniform 30% | 442 | 381 |
| Ambiguity-Aware 30% | 417 | 365 |

Uniform 15% masking exhibits nearly unchanged aggregate accuracy
despite substantial individual prediction changes.

This demonstrates why aggregate performance metrics alone
do not fully characterize prediction stability.

## Class-wise Sensitivity

Euphemistic examples exhibit higher prediction flip rates than
literal examples across all four training conditions.

This suggests that target expressions may contain useful
classification information. Reduced lexical sensitivity should
not automatically be interpreted as improved contextual reasoning.

## Seed Variability

The relative ordering of masking conditions varies across seeds.
Consequently, the aggregate stability advantage is not consistent
across every individual training seed.

## Limitations

- These analyses are exploratory and descriptive.
- The 29,232 predictions represent repeated evaluations of
  2,436 sentences, not independent observations.
- No additional statistical significance claim is made.
- Probability shifts are pooled over prediction rows, which
  differs from averaging fold-level means.
- Lower prediction sensitivity does not necessarily establish
  better contextual understanding.
- The original research question and negative primary result
  remain unchanged.

## Reproduction

    python NLPTRIO_sensitivity_analysis.py

    python -m unittest discover -s tests -v

## Figures

![Prediction flip rates](../nlptrio_results/sensitivity_analysis/flip_rates.png)

![Probability shift distribution](../nlptrio_results/sensitivity_analysis/probability_shift.png)

![Class-wise sensitivity](../nlptrio_results/sensitivity_analysis/class_sensitivity.png)
