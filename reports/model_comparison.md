# Churn Model Comparison

Generated from the current temporal snapshots by `src/model_evaluation.py`. Metrics below are read from the generated evaluation table.

## Temporal method and leakage controls

The 2010-06-01 and 2010-12-01 snapshots are combined for fitting the two machine-learning pipelines. The 2011-06-01 snapshot is the primary out-of-time test. The first two rows per snapshot are in-sample training diagnostics because both training snapshots were included in fitting; the final-test rows are predictions from models that were never fit, preprocessed, selected, tuned, or threshold-adjusted on final-test data.

Model fitting used 6,148 customer-snapshot rows from these training snapshots: 2010-06-01, 2010-12-01. Final-test rows excluded from fitting: 2,659. `final_test_excluded_from_fit` was recorded as True.

Customers may appear in both training snapshots and therefore can contribute repeated customer histories to the fit. The snapshots are temporal observations, not independent customer samples. The out-of-time evaluation is separated by time but is not a customer-disjoint holdout.

Only these predictive features were used: `recency_days`, `frequency_invoice_count`, `monetary_spend`, `total_quantity`, `average_order_value`. CustomerID, snapshot date, snapshot role, and outcome-window information were excluded.

## Model configurations

- **Recency baseline:** predicts churn when `recency_days >= 90`; otherwise predicts non-churn. The threshold is fixed. Ranking uses raw `recency_days`, a monotonic score rather than a probability. Brier score is not applicable.
- **Logistic regression:** `Pipeline(StandardScaler(), LogisticRegression(alpha=1.0, l1_ratio=0.0, solver='lbfgs', max_iter=2000))`, giving L2 regularisation in the pinned scikit-learn 1.10 API. The classifier's default 0.5 probability threshold is used without tuning.
- **Gradient boosting:** `Pipeline(GradientBoostingClassifier(n_estimators=120, learning_rate=0.05, max_depth=2, min_samples_leaf=20, random_state=42))`. The classifier's default 0.5 probability threshold is used without tuning.

Both fitted ML pipelines are saved intact with preprocessing/model steps to `models/`.

## Performance by snapshot

Confusion entries are ordered `TN/FP/FN/TP`. Training rows are explicitly marked as **in-sample training diagnostics**; the June 2011 rows are the **primary out-of-time test**.

| Snapshot | Evaluation partition | Approach | Customers | Churn prevalence | TN/FP/FN/TP | Precision | Recall | F1 | Average precision | ROC-AUC | Brier |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2010-06-01 | in-sample training diagnostic | gradient_boosting | 2,669 | 50.09% | 644/688/156/1181 | 0.632 | 0.883 | 0.737 | 0.738 | 0.765 | 0.204 |
| 2010-06-01 | in-sample training diagnostic | logistic_regression | 2,669 | 50.09% | 554/778/134/1203 | 0.607 | 0.900 | 0.725 | 0.696 | 0.738 | 0.214 |
| 2010-06-01 | in-sample training diagnostic | recency_baseline | 2,669 | 50.09% | 1129/203/894/443 | 0.686 | 0.331 | 0.447 | 0.635 | 0.652 | n/a |
| 2010-12-01 | in-sample training diagnostic | gradient_boosting | 3,479 | 62.06% | 740/580/390/1769 | 0.753 | 0.819 | 0.785 | 0.819 | 0.764 | 0.187 |
| 2010-12-01 | in-sample training diagnostic | logistic_regression | 3,479 | 62.06% | 700/620/371/1788 | 0.743 | 0.828 | 0.783 | 0.800 | 0.748 | 0.192 |
| 2010-12-01 | in-sample training diagnostic | recency_baseline | 3,479 | 62.06% | 1210/110/1667/492 | 0.817 | 0.228 | 0.356 | 0.751 | 0.662 | n/a |
| 2011-06-01 | primary out-of-time test | gradient_boosting | 2,659 | 49.94% | 588/743/129/1199 | 0.617 | 0.903 | 0.733 | 0.700 | 0.751 | 0.208 |
| 2011-06-01 | primary out-of-time test | logistic_regression | 2,659 | 49.94% | 548/783/122/1206 | 0.606 | 0.908 | 0.727 | 0.686 | 0.739 | 0.214 |
| 2011-06-01 | primary out-of-time test | recency_baseline | 2,659 | 49.94% | 1106/225/853/475 | 0.679 | 0.358 | 0.468 | 0.639 | 0.659 | n/a |

## Reading the metrics and calibration

Precision, recall, F1, and the confusion matrix describe classification at the chosen label threshold. Average precision and ROC-AUC describe how well a ranking score orders customers across thresholds. Brier score evaluates squared probability error and is only applicable where a model provides probabilities; the baseline's recency score is not a calibrated probability.

Calibration/reliability plots for both machine-learning models use only final-test predictions and probabilities. On the final test, gradient boosting has the lower Brier score (0.2083 versus 0.2138). This is a comparative probabilistic score, not proof that either model is calibrated; inspect the reliability diagram as well. The plot is a diagnostic and no post-hoc probability calibration was fitted.

No single metric is used to declare a winning approach. Compare thresholded errors, ranking metrics, probability quality, and the differing roles of the snapshots together. Any one-class slice has undefined ranking metrics and is marked `n/a` in the CSV/report; precision/recall/F1 remain calculated with zero-division handling.

Artifacts: `outputs/model_metrics.csv`, `outputs/model_predictions.csv`, `outputs/calibration_plot.png`, `models/logistic_regression_pipeline.joblib`, and `models/gradient_boosting_pipeline.joblib`.
