# Model development and evaluation

## Temporal method

Rows from the 2010-06-01 and 2010-12-01 snapshots are combined to fit the two ML pipelines. The 2011-06-01 snapshot is the primary out-of-time test. No random customer split is used. Training snapshots are in-sample diagnostics because both were included in fitting. Customers may appear in both training snapshots, so the stacked training rows are not independent customers. The final test is time-separated, not necessarily customer-disjoint.

The pipeline fits preprocessing only on training-role rows. Final-test rows are excluded from fitting, feature selection, tuning, and threshold selection. Fitted on 6,148 rows from 2010-06-01, 2010-12-01; excluded final-test rows: 2,659.

## Approved features and configurations

Only `recency_days`, `frequency_invoice_count`, `monetary_spend`, `total_quantity`, `average_order_value` are predictive inputs. CustomerID and snapshot metadata are identifiers only.

- **Recency baseline:** fixed rule `recency_days >= 90`; raw recency is a monotonic ranking score, not probability; Brier is not applicable.
- **Logistic Regression:** `Pipeline(StandardScaler(), LogisticRegression(alpha=1.0, l1_ratio=0.0, solver='lbfgs', max_iter=2000))`, L2 regularisation for pinned scikit-learn 1.10.
- **Gradient Boosting:** `Pipeline(GradientBoostingClassifier(n_estimators=120, learning_rate=0.05, max_depth=2, min_samples_leaf=20, random_state=42))`.

The two classifier pipelines use their default 0.5 threshold. No extensive parameter search or post-hoc calibration is performed.

## Metrics and current results

Precision, recall, F1, and confusion matrices evaluate classification at a fixed decision rule. Average Precision and ROC-AUC evaluate ranking across thresholds. Brier score evaluates probability error and is not available for the non-probabilistic baseline. Reliability plots compare final-test predicted probability bins with observed churn fractions. Ranking metrics are marked unavailable when an actual class is missing.

| Snapshot | Evaluation partition | Approach | Customers | Precision | Recall | F1 | Average precision | ROC-AUC | Brier |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2010-06-01 | in-sample training diagnostic | gradient_boosting | 2,669 | 0.632 | 0.883 | 0.737 | 0.738 | 0.765 | 0.204 |
| 2010-06-01 | in-sample training diagnostic | logistic_regression | 2,669 | 0.607 | 0.900 | 0.725 | 0.696 | 0.738 | 0.214 |
| 2010-06-01 | in-sample training diagnostic | recency_baseline | 2,669 | 0.686 | 0.331 | 0.447 | 0.635 | 0.652 | n/a |
| 2010-12-01 | in-sample training diagnostic | gradient_boosting | 3,479 | 0.753 | 0.819 | 0.785 | 0.819 | 0.764 | 0.187 |
| 2010-12-01 | in-sample training diagnostic | logistic_regression | 3,479 | 0.743 | 0.828 | 0.783 | 0.800 | 0.748 | 0.192 |
| 2010-12-01 | in-sample training diagnostic | recency_baseline | 3,479 | 0.817 | 0.228 | 0.356 | 0.751 | 0.662 | n/a |
| 2011-06-01 | primary out-of-time test | gradient_boosting | 2,659 | 0.617 | 0.903 | 0.733 | 0.700 | 0.751 | 0.208 |
| 2011-06-01 | primary out-of-time test | logistic_regression | 2,659 | 0.606 | 0.908 | 0.727 | 0.686 | 0.739 | 0.214 |
| 2011-06-01 | primary out-of-time test | recency_baseline | 2,659 | 0.679 | 0.358 | 0.468 | 0.639 | 0.659 | n/a |

On the current final-test run, gradient boosting has the lower Brier score (0.2083 versus 0.2138); see the reliability plot and full report. Compare classification, ranking, probability quality, and snapshot role together; do not select a model by one metric alone. The detailed comparison and observations are in `reports/model_comparison.md`.
