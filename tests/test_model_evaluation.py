from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.model_evaluation import evaluate_predictions, evaluate_prediction_table


def test_metrics_are_deterministic_and_confusion_matrix_is_explicit():
    result = evaluate_predictions(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 1, 1, 0],
        ranking_score=[0.1, 0.4, 0.35, 0.8],
        probability=[0.1, 0.4, 0.35, 0.8],
    )
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (1, 1, 1, 1)
    assert result["customer_count"] == 4
    assert result["churn_prevalence"] == 0.5
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)
    assert result["average_precision"] == pytest.approx(5 / 6)
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["brier_score"] == pytest.approx(0.158125)
    assert result["brier_applicable"] is True


def test_baseline_probability_metric_is_not_applicable():
    result = evaluate_predictions(
        y_true=[0, 1], y_pred=[0, 1], ranking_score=[10, 90], probability=None
    )
    assert np.isnan(result["brier_score"])
    assert result["brier_applicable"] is False
    assert result["average_precision"] == 1
    assert result["roc_auc"] == 1


def test_single_class_metrics_handle_undefined_ranking_scores():
    result = evaluate_predictions(y_true=[1, 1], y_pred=[1, 0], ranking_score=[0.8, 0.2])
    assert result["tn"] == 0
    assert result["tp"] == 1
    assert result["ranking_metric_status"] == "not_defined_single_actual_class"
    assert np.isnan(result["average_precision"])
    assert np.isnan(result["roc_auc"])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"y_true": [], "y_pred": [], "ranking_score": []}, "non-empty"),
        ({"y_true": [0, 1], "y_pred": [0], "ranking_score": [0.1, 0.9]}, "equal lengths"),
        ({"y_true": [0, 1], "y_pred": [0, 1], "ranking_score": [0.1, np.nan]}, "finite"),
        ({"y_true": [0, 1], "y_pred": [0, 1], "ranking_score": [0.1, 0.9], "probability": [0.1, 1.2]}, "between 0 and 1"),
    ],
)
def test_invalid_metric_inputs_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        evaluate_predictions(**kwargs)


def test_training_and_final_test_results_have_distinct_partition_labels():
    predictions = pd.DataFrame({
        "snapshot_date": ["2010-06-01", "2011-06-01"],
        "snapshot_role": ["training", "final_test"],
        "actual_churn": [0, 1],
        "predicted_churn": [0, 1],
        "model_name": ["recency_baseline", "recency_baseline"],
        "ranking_score": [20.0, 100.0],
        "predicted_probability": [np.nan, np.nan],
    })
    fit_audit = {
        "training_rows": 10,
        "training_snapshot_dates": ["2010-06-01", "2010-12-01"],
        "final_test_excluded_from_fit": True,
    }
    result = evaluate_prediction_table(predictions, fit_audit)
    assert result["evaluation_partition"].tolist() == [
        "in-sample training diagnostic", "primary out-of-time test"
    ]
    assert result["final_test_excluded_from_fit"].all()

