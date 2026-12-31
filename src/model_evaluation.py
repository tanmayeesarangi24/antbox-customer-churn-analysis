"""Create temporal predictions, metrics, calibration plots, and model report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:  # package import in tests, sibling import when run as a script
    from .churn_models import (
        DEFAULT_MODEL_DIR,
        DEFAULT_SNAPSHOT_PATH,
        LABEL_COLUMN,
        PREDICTIVE_FEATURE_COLUMNS,
        train_models,
        validate_snapshot_data,
    )
except ImportError:  # pragma: no cover - exercised by src/run_pipeline.py
    from churn_models import (
        DEFAULT_MODEL_DIR,
        DEFAULT_SNAPSHOT_PATH,
        LABEL_COLUMN,
        PREDICTIVE_FEATURE_COLUMNS,
        train_models,
        validate_snapshot_data,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "model_comparison.md"
DEFAULT_DOC = PROJECT_ROOT / "docs" / "03_model_evaluation.md"
BASELINE_NAME = "recency_baseline"
ML_MODEL_NAMES = ("logistic_regression", "gradient_boosting")


def evaluate_predictions(
    y_true: Any,
    y_pred: Any,
    ranking_score: Any,
    probability: Any | None = None,
) -> dict[str, Any]:
    """Calculate classification, ranking, and probability metrics safely."""
    truth = np.asarray(y_true, dtype=int)
    labels = np.asarray(y_pred, dtype=int)
    score = np.asarray(ranking_score, dtype=float)
    if truth.ndim != 1 or len(truth) == 0:
        raise ValueError("Evaluation requires a non-empty one-dimensional label array.")
    if not np.isin(truth, [0, 1]).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Actual and predicted labels must be binary values 0 and 1.")
    if not (len(truth) == len(labels) == len(score)):
        raise ValueError("Labels and ranking scores must have equal lengths.")
    if not np.isfinite(score).all():
        raise ValueError("Ranking scores must be finite.")
    probability_values: np.ndarray | None = None
    if probability is not None:
        probability_values = np.asarray(probability, dtype=float)
        if len(probability_values) != len(truth):
            raise ValueError("Probability and label arrays must have equal lengths.")
        if not np.isfinite(probability_values).all() or ((probability_values < 0) | (probability_values > 1)).any():
            raise ValueError("Predicted probabilities must be finite values between 0 and 1.")

    tn, fp, fn, tp = confusion_matrix(truth, labels, labels=[0, 1]).ravel()
    has_both_classes = np.unique(truth).size == 2
    average_precision = average_precision_score(truth, score) if has_both_classes else np.nan
    roc_auc = roc_auc_score(truth, score) if has_both_classes else np.nan
    return {
        "customer_count": int(len(truth)),
        "churn_prevalence": float(truth.mean()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(truth, labels, zero_division=0)),
        "recall": float(recall_score(truth, labels, zero_division=0)),
        "f1": float(f1_score(truth, labels, zero_division=0)),
        "average_precision": float(average_precision),
        "roc_auc": float(roc_auc),
        "brier_score": float(brier_score_loss(truth, probability_values)) if probability_values is not None else np.nan,
        "brier_applicable": probability_values is not None,
        "ranking_metric_status": "ok" if has_both_classes else "not_defined_single_actual_class",
    }


def build_prediction_table(snapshots: pd.DataFrame, models: dict[str, Any]) -> pd.DataFrame:
    """Generate predictions for all snapshots from the three approved approaches."""
    validate_snapshot_data(snapshots)
    if set(models) != set(ML_MODEL_NAMES):
        raise ValueError(f"Expected the two fitted ML models: {', '.join(ML_MODEL_NAMES)}")
    output: list[pd.DataFrame] = []
    for (snapshot_date, role), group in snapshots.groupby(["snapshot_date", "snapshot_role"], sort=True):
        X = group.loc[:, list(PREDICTIVE_FEATURE_COLUMNS)]
        actual = group[LABEL_COLUMN].astype(int).to_numpy()
        baseline_label = (group["recency_days"].to_numpy(dtype=float) >= 90).astype(int)
        baseline_score = group["recency_days"].to_numpy(dtype=float)
        output.append(pd.DataFrame({
            "customer_id": group["customer_id"].to_numpy(),
            "snapshot_date": snapshot_date,
            "snapshot_role": role,
            "actual_churn": actual,
            "model_name": BASELINE_NAME,
            "predicted_churn": baseline_label,
            "predicted_probability": np.nan,
            "ranking_score": baseline_score,
            "score_type": "monotonic_recency_score_not_probability",
        }))
        for model_name, model in models.items():
            probabilities = np.asarray(model.predict_proba(X), dtype=float)[:, 1]
            labels = np.asarray(model.predict(X), dtype=int)
            if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
                raise ValueError(f"{model_name} returned invalid predicted probabilities.")
            if not np.isin(labels, [0, 1]).all():
                raise ValueError(f"{model_name} returned non-binary predicted labels.")
            output.append(pd.DataFrame({
                "customer_id": group["customer_id"].to_numpy(),
                "snapshot_date": snapshot_date,
                "snapshot_role": role,
                "actual_churn": actual,
                "model_name": model_name,
                "predicted_churn": labels,
                "predicted_probability": probabilities,
                "ranking_score": probabilities,
                "score_type": "predicted_probability",
            }))
    return pd.concat(output, ignore_index=True)


def evaluate_prediction_table(predictions: pd.DataFrame, fit_audit: dict[str, Any]) -> pd.DataFrame:
    """Calculate metrics separately for each model and each temporal snapshot."""
    required = {
        "snapshot_date", "snapshot_role", "actual_churn", "predicted_churn",
        "model_name", "ranking_score", "predicted_probability",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction table is missing columns: {', '.join(sorted(missing))}")
    rows: list[dict[str, Any]] = []
    for (date, role, model_name), group in predictions.groupby(
        ["snapshot_date", "snapshot_role", "model_name"], sort=True
    ):
        probability = None
        if group["predicted_probability"].notna().all():
            probability = group["predicted_probability"].to_numpy(dtype=float)
        row = evaluate_predictions(
            group["actual_churn"],
            group["predicted_churn"],
            group["ranking_score"],
            probability,
        )
        row.update({
            "snapshot_date": pd.Timestamp(date).strftime("%Y-%m-%d"),
            "snapshot_role": role,
            "evaluation_partition": (
                "in-sample training diagnostic" if role == "training" else "primary out-of-time test"
            ),
            "model_name": model_name,
            "training_rows": fit_audit["training_rows"],
            "training_snapshot_dates": ";".join(fit_audit["training_snapshot_dates"]),
            "final_test_excluded_from_fit": fit_audit["final_test_excluded_from_fit"],
        })
        rows.append(row)
    result = pd.DataFrame(rows)
    return result[
        ["snapshot_date", "snapshot_role", "evaluation_partition", "model_name", "customer_count",
         "churn_prevalence", "tn", "fp", "fn", "tp", "precision", "recall", "f1",
         "average_precision", "roc_auc", "brier_score", "brier_applicable", "ranking_metric_status",
         "training_rows", "training_snapshot_dates", "final_test_excluded_from_fit"]
    ]


def write_calibration_plot(predictions: pd.DataFrame, output_path: Path) -> None:
    """Write a final-test reliability diagram for the two ML models."""
    test = predictions.loc[predictions["snapshot_role"].eq("final_test")]
    fig, axis = plt.subplots(figsize=(7, 6))
    axis.plot([0, 1], [0, 1], linestyle="--", color="black", label="Perfect calibration")
    for model_name in ML_MODEL_NAMES:
        rows = test.loc[test["model_name"].eq(model_name)]
        if rows.empty or rows["predicted_probability"].isna().any():
            raise ValueError(f"Final-test probabilities are unavailable for {model_name}.")
        observed, predicted = calibration_curve(
            rows["actual_churn"], rows["predicted_probability"], n_bins=10, strategy="quantile"
        )
        axis.plot(predicted, observed, marker="o", label=model_name.replace("_", " "))
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability", ylabel="Observed churn fraction",
             title="Final out-of-time test reliability diagram")
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _format_number(value: Any, digits: int = 3) -> str:
    return "n/a" if pd.isna(value) else f"{float(value):.{digits}f}"


def write_model_comparison_report(
    metrics: pd.DataFrame,
    fit_audit: dict[str, Any],
    report_path: Path = DEFAULT_REPORT,
) -> None:
    """Write model methodology and actual measured performance to Markdown."""
    rows: list[str] = []
    for _, item in metrics.iterrows():
        rows.append(
            f"| {item['snapshot_date']} | {item['evaluation_partition']} | {item['model_name']} | "
            f"{int(item['customer_count']):,} | {_format_number(item['churn_prevalence'] * 100, 2)}% | "
            f"{int(item['tn'])}/{int(item['fp'])}/{int(item['fn'])}/{int(item['tp'])} | "
            f"{_format_number(item['precision'])} | {_format_number(item['recall'])} | {_format_number(item['f1'])} | "
            f"{_format_number(item['average_precision'])} | {_format_number(item['roc_auc'])} | "
            f"{_format_number(item['brier_score'])} |"
        )
    test_metrics = metrics.loc[
        (metrics["snapshot_role"] == "final_test") & metrics["brier_applicable"]
    ].set_index("model_name")
    if len(test_metrics) == len(ML_MODEL_NAMES):
        brier_order = test_metrics["brier_score"].sort_values()
        lower_name = brier_order.index[0].replace("_", " ")
        lower_value = float(brier_order.iloc[0])
        higher_value = float(brier_order.iloc[-1])
        calibration_note = (
            f"On the final test, {lower_name} has the lower Brier score "
            f"({lower_value:.4f} versus {higher_value:.4f}). This is a comparative probabilistic score, "
            "not proof that either model is calibrated; inspect the reliability diagram as well."
        )
    else:
        calibration_note = "Calibration comparison was unavailable because final-test probabilities were incomplete."
    feature_columns_text = ", ".join(f"`{name}`" for name in PREDICTIVE_FEATURE_COLUMNS)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    body = f'''# Churn Model Comparison

Generated from the current temporal snapshots by `src/model_evaluation.py`. Metrics below are read from the generated evaluation table.

## Temporal method and leakage controls

The 2010-06-01 and 2010-12-01 snapshots are combined for fitting the two machine-learning pipelines. The 2011-06-01 snapshot is the primary out-of-time test. The first two rows per snapshot are in-sample training diagnostics because both training snapshots were included in fitting; the final-test rows are predictions from models that were never fit, preprocessed, selected, tuned, or threshold-adjusted on final-test data.

Model fitting used {fit_audit['training_rows']:,} customer-snapshot rows from these training snapshots: {', '.join(fit_audit['training_snapshot_dates'])}. Final-test rows excluded from fitting: {fit_audit['final_test_rows_excluded_from_fit']:,}. `final_test_excluded_from_fit` was recorded as {fit_audit['final_test_excluded_from_fit']}.

Customers may appear in both training snapshots and therefore can contribute repeated customer histories to the fit. The snapshots are temporal observations, not independent customer samples. The out-of-time evaluation is separated by time but is not a customer-disjoint holdout.

Only these predictive features were used: {feature_columns_text}. CustomerID, snapshot date, snapshot role, and outcome-window information were excluded.

## Model configurations

- **Recency baseline:** predicts churn when `recency_days >= 90`; otherwise predicts non-churn. The threshold is fixed. Ranking uses raw `recency_days`, a monotonic score rather than a probability. Brier score is not applicable.
- **Logistic regression:** `Pipeline(StandardScaler(), LogisticRegression(alpha=1.0, l1_ratio=0.0, solver='lbfgs', max_iter=2000))`, giving L2 regularisation in the pinned scikit-learn 1.10 API. The classifier's default 0.5 probability threshold is used without tuning.
- **Gradient boosting:** `Pipeline(GradientBoostingClassifier(n_estimators=120, learning_rate=0.05, max_depth=2, min_samples_leaf=20, random_state=42))`. The classifier's default 0.5 probability threshold is used without tuning.

Both fitted ML pipelines are saved intact with preprocessing/model steps to `models/`.

## Performance by snapshot

Confusion entries are ordered `TN/FP/FN/TP`. Training rows are explicitly marked as **in-sample training diagnostics**; the June 2011 rows are the **primary out-of-time test**.

| Snapshot | Evaluation partition | Approach | Customers | Churn prevalence | TN/FP/FN/TP | Precision | Recall | F1 | Average precision | ROC-AUC | Brier |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Reading the metrics and calibration

Precision, recall, F1, and the confusion matrix describe classification at the chosen label threshold. Average precision and ROC-AUC describe how well a ranking score orders customers across thresholds. Brier score evaluates squared probability error and is only applicable where a model provides probabilities; the baseline's recency score is not a calibrated probability.

Calibration/reliability plots for both machine-learning models use only final-test predictions and probabilities. {calibration_note} The plot is a diagnostic and no post-hoc probability calibration was fitted.

No single metric is used to declare a winning approach. Compare thresholded errors, ranking metrics, probability quality, and the differing roles of the snapshots together. Any one-class slice has undefined ranking metrics and is marked `n/a` in the CSV/report; precision/recall/F1 remain calculated with zero-division handling.

Artifacts: `outputs/model_metrics.csv`, `outputs/model_predictions.csv`, `outputs/calibration_plot.png`, `models/logistic_regression_pipeline.joblib`, and `models/gradient_boosting_pipeline.joblib`.
'''
    report_path.write_text(body, encoding="utf-8")


def write_model_documentation(
    metrics: pd.DataFrame,
    fit_audit: dict[str, Any],
    doc_path: Path = DEFAULT_DOC,
) -> None:
    """Keep the model guide aligned with the latest generated performance."""
    rows: list[str] = []
    for _, item in metrics.iterrows():
        rows.append(
            f"| {item['snapshot_date']} | {item['evaluation_partition']} | {item['model_name']} | "
            f"{int(item['customer_count']):,} | {_format_number(item['precision'])} | "
            f"{_format_number(item['recall'])} | {_format_number(item['f1'])} | "
            f"{_format_number(item['average_precision'])} | {_format_number(item['roc_auc'])} | "
            f"{_format_number(item['brier_score'])} |"
        )
    final_rows = metrics.loc[
        (metrics["snapshot_role"] == "final_test") & metrics["brier_applicable"]
    ].set_index("model_name")
    calibration_note = "The final-test calibration comparison is unavailable."
    if len(final_rows) == len(ML_MODEL_NAMES):
        ordered = final_rows["brier_score"].sort_values()
        calibration_note = (
            f"On the current final-test run, {ordered.index[0].replace('_', ' ')} has the lower Brier score "
            f"({ordered.iloc[0]:.4f} versus {ordered.iloc[-1]:.4f}); see the reliability plot and full report."
        )
    feature_columns_text = ", ".join(f"`{name}`" for name in PREDICTIVE_FEATURE_COLUMNS)
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    body = f'''# Model development and evaluation

## Temporal method

Rows from the 2010-06-01 and 2010-12-01 snapshots are combined to fit the two ML pipelines. The 2011-06-01 snapshot is the primary out-of-time test. No random customer split is used. Training snapshots are in-sample diagnostics because both were included in fitting. Customers may appear in both training snapshots, so the stacked training rows are not independent customers. The final test is time-separated, not necessarily customer-disjoint.

The pipeline fits preprocessing only on training-role rows. Final-test rows are excluded from fitting, feature selection, tuning, and threshold selection. Fitted on {fit_audit['training_rows']:,} rows from {', '.join(fit_audit['training_snapshot_dates'])}; excluded final-test rows: {fit_audit['final_test_rows_excluded_from_fit']:,}.

## Approved features and configurations

Only {feature_columns_text} are predictive inputs. CustomerID and snapshot metadata are identifiers only.

- **Recency baseline:** fixed rule `recency_days >= 90`; raw recency is a monotonic ranking score, not probability; Brier is not applicable.
- **Logistic Regression:** `Pipeline(StandardScaler(), LogisticRegression(alpha=1.0, l1_ratio=0.0, solver='lbfgs', max_iter=2000))`, L2 regularisation for pinned scikit-learn 1.10.
- **Gradient Boosting:** `Pipeline(GradientBoostingClassifier(n_estimators=120, learning_rate=0.05, max_depth=2, min_samples_leaf=20, random_state=42))`.

The two classifier pipelines use their default 0.5 threshold. No extensive parameter search or post-hoc calibration is performed.

## Metrics and current results

Precision, recall, F1, and confusion matrices evaluate classification at a fixed decision rule. Average Precision and ROC-AUC evaluate ranking across thresholds. Brier score evaluates probability error and is not available for the non-probabilistic baseline. Reliability plots compare final-test predicted probability bins with observed churn fractions. Ranking metrics are marked unavailable when an actual class is missing.

| Snapshot | Evaluation partition | Approach | Customers | Precision | Recall | F1 | Average precision | ROC-AUC | Brier |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

{calibration_note} Compare classification, ranking, probability quality, and snapshot role together; do not select a model by one metric alone. The detailed comparison and observations are in `reports/model_comparison.md`.
'''
    doc_path.write_text(body, encoding="utf-8")


def run_model_evaluation(
    snapshots: pd.DataFrame | None = None,
    snapshot_path: Path = DEFAULT_SNAPSHOT_PATH,
    model_dir: Path = DEFAULT_MODEL_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Path = DEFAULT_REPORT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit approved models on training snapshots and generate evaluation artifacts."""
    if snapshots is None:
        if not snapshot_path.is_file():
            raise FileNotFoundError(f"Temporal snapshots not found: {snapshot_path}")
        snapshots = pd.read_csv(snapshot_path, parse_dates=["snapshot_date"])
    validate_snapshot_data(snapshots)
    models, fit_audit = train_models(snapshots, model_dir=model_dir)
    predictions = build_prediction_table(snapshots, models)
    metrics = evaluate_prediction_table(predictions, fit_audit)

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "model_predictions.csv", index=False)
    metrics.to_csv(output_dir / "model_metrics.csv", index=False)
    write_calibration_plot(predictions, output_dir / "calibration_plot.png")
    write_model_comparison_report(metrics, fit_audit, report_path)
    write_model_documentation(metrics, fit_audit)
    print(f"Fitted ML pipelines on {fit_audit['training_rows']:,} training snapshot rows only.")
    print(f"Saved model metrics: {output_dir / 'model_metrics.csv'}")
    print(f"Saved model predictions: {output_dir / 'model_predictions.csv'}")
    print(f"Saved calibration plot: {output_dir / 'calibration_plot.png'}")
    print(f"Saved model comparison report: {report_path}")
    print(f"Updated model evaluation documentation: {DEFAULT_DOC}")
    return metrics, predictions
