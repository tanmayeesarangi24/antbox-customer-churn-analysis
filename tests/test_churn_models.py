from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.churn_models import (
    PREDICTIVE_FEATURE_COLUMNS,
    build_model_pipelines,
    train_models,
    validate_snapshot_data,
)
from src.model_evaluation import BASELINE_NAME, build_prediction_table


def sample_snapshots() -> pd.DataFrame:
    rows = []
    dates_and_roles = [
        ("2010-06-01", "training", [10, 89], [0, 1]),
        ("2010-12-01", "training", [25, 110], [0, 1]),
        ("2011-06-01", "final_test", [15, 120], [0, 1]),
    ]
    customer_id = 1
    for date, role, recencies, labels in dates_and_roles:
        for index, (recency, label) in enumerate(zip(recencies, labels)):
            rows.append({
                "snapshot_date": pd.Timestamp(date),
                "customer_id": customer_id,
                "snapshot_role": role,
                "recency_days": recency,
                "frequency_invoice_count": 1 + index,
                "monetary_spend": 20.0 + customer_id,
                "total_quantity": 2 + index,
                "average_order_value": (20.0 + customer_id) / (1 + index),
                "churn_90d": label,
            })
            customer_id += 1
    return pd.DataFrame(rows)


def test_only_approved_features_and_complete_pipelines():
    models = build_model_pipelines()
    assert tuple(PREDICTIVE_FEATURE_COLUMNS) == (
        "recency_days", "frequency_invoice_count", "monetary_spend", "total_quantity", "average_order_value"
    )
    assert set(models) == {"logistic_regression", "gradient_boosting"}
    assert "scaler" in models["logistic_regression"].named_steps
    logistic = models["logistic_regression"].named_steps["classifier"]
    assert logistic.alpha == 1.0
    assert logistic.l1_ratio == 0.0
    for model in models.values():
        assert set(model.get_params(deep=False)) >= {"steps", "memory", "verbose"}


def test_fit_receives_training_rows_only_and_only_approved_features():
    class FitSpy:
        def fit(self, X, y):
            self.fit_features = X.copy()
            self.fit_labels = y.copy()
            return self

    spies = {"logistic_regression": FitSpy(), "gradient_boosting": FitSpy()}
    data = sample_snapshots()
    data.loc[data["snapshot_role"].eq("final_test"), "recency_days"] = 9999
    models, audit = train_models(data, model_dir=None, model_factory=lambda: spies)
    assert models is spies
    assert audit["training_rows"] == 4
    assert audit["training_snapshot_dates"] == ["2010-06-01", "2010-12-01"]
    assert audit["final_test_rows_excluded_from_fit"] == 2
    assert audit["final_test_excluded_from_fit"] is True
    for spy in spies.values():
        assert len(spy.fit_features) == 4
        assert list(spy.fit_features.columns) == list(PREDICTIVE_FEATURE_COLUMNS)
        assert 9999 not in spy.fit_features["recency_days"].values
        assert len(spy.fit_labels) == 4


def test_models_return_bounded_probabilities_binary_labels_and_baseline_rule():
    data = sample_snapshots()
    models, _ = train_models(data, model_dir=None)
    predictions = build_prediction_table(data, models)
    assert set(predictions["model_name"]) == {
        BASELINE_NAME, "logistic_regression", "gradient_boosting"
    }
    ml_predictions = predictions.loc[predictions["model_name"].ne(BASELINE_NAME)]
    assert ml_predictions["predicted_probability"].between(0, 1).all()
    assert ml_predictions["predicted_churn"].isin([0, 1]).all()
    baseline = predictions.loc[predictions["model_name"].eq(BASELINE_NAME)]
    expected = baseline["customer_id"].map(data.set_index("customer_id")["recency_days"])
    assert np.array_equal(baseline["predicted_churn"].to_numpy(), (expected.to_numpy() >= 90).astype(int))
    assert baseline["predicted_probability"].isna().all()
    assert (baseline["score_type"] == "monotonic_recency_score_not_probability").all()


def test_invalid_missing_and_nonbinary_inputs_fail_clearly():
    data = sample_snapshots()
    missing = data.copy()
    missing.loc[0, "monetary_spend"] = np.nan
    with pytest.raises(ValueError, match="Predictive features contain missing values"):
        validate_snapshot_data(missing)
    invalid_label = data.copy()
    invalid_label.loc[0, "churn_90d"] = 2
    with pytest.raises(ValueError, match="binary values"):
        validate_snapshot_data(invalid_label)
    with pytest.raises(ValueError, match="missing required columns"):
        validate_snapshot_data(data.drop(columns="customer_id"))

