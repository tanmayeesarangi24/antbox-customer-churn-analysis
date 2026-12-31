from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from app.calculations import calculate_campaign_view
from app.data_loader import load_project_data, lookup_customer
from src.targeting import CampaignConfig


def synthetic_data() -> dict[str, pd.DataFrame]:
    ids = [101, 102, 103, 104]
    snapshots = pd.DataFrame({
        "snapshot_date": ["2011-06-01"] * 4,
        "snapshot_role": ["final_test"] * 4,
        "customer_id": ids,
        "recency_days": [150, 120, 80, 30],
        "frequency_invoice_count": [1, 2, 4, 8],
        "monetary_spend": [40.0, 160.0, 500.0, 1000.0],
        "total_quantity": [2, 7, 20, 40],
        "average_order_value": [40.0, 80.0, 125.0, 125.0],
        "churn_90d": [1, 1, 0, 0],
    })
    predictions = pd.DataFrame({
        "customer_id": ids,
        "snapshot_date": ["2011-06-01"] * 4,
        "snapshot_role": ["final_test"] * 4,
        "model_name": ["logistic_regression"] * 4,
        "predicted_churn": [1, 1, 0, 0],
        "predicted_probability": [0.9, 0.7, 0.4, 0.1],
    })
    transactions = pd.DataFrame({
        "customer_id": ids,
        "invoice_date": ["2011-05-01"] * 4,
        "line_revenue": [100.0, 300.0, 200.0, 100.0],
    })
    metrics = pd.DataFrame({
        "snapshot_date": ["2011-06-01"] * 3,
        "snapshot_role": ["final_test"] * 3,
        "model_name": ["recency_baseline", "logistic_regression", "gradient_boosting"],
        "precision": [0.5, 0.6, 0.7], "recall": [0.5, 0.6, 0.7], "f1": [0.5, 0.6, 0.7],
        "average_precision": [0.5, 0.6, 0.7], "roc_auc": [0.5, 0.6, 0.7], "brier_score": [float("nan"), 0.2, 0.18],
    })
    return {"snapshots": snapshots, "transactions": transactions, "model_predictions": predictions, "model_metrics": metrics}


def test_loader_reads_actual_model_comparison_data(tmp_path: Path) -> None:
    data = synthetic_data()
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "outputs").mkdir()
    data["snapshots"].to_csv(tmp_path / "data/processed/backtest_snapshots.csv", index=False)
    data["transactions"].to_csv(tmp_path / "data/processed/cleaned_transactions.csv", index=False)
    data["model_metrics"].to_csv(tmp_path / "outputs/model_metrics.csv", index=False)
    data["model_predictions"].to_csv(tmp_path / "outputs/model_predictions.csv", index=False)
    loaded = load_project_data(tmp_path)
    assert set(loaded["model_metrics"]["model_name"]) == {"recency_baseline", "logistic_regression", "gradient_boosting"}
    assert len(loaded["model_predictions"]) == 4


def test_loader_reports_missing_file_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Required snapshots file is missing"):
        load_project_data(tmp_path)


@pytest.mark.parametrize("bad_id", ["unknown", "999999"])
def test_unknown_customer_lookup_returns_none(bad_id: str) -> None:
    data = synthetic_data()
    config = CampaignConfig("percentage", targeting_percentage=50)
    view = calculate_campaign_view(data, config, bootstrap_iterations=4)
    assert lookup_customer(data, bad_id, view["recommendations"]) is None


def test_customer_lookup_uses_saved_probability_and_current_policy_results() -> None:
    data = synthetic_data()
    view = calculate_campaign_view(data, CampaignConfig("fixed", quarterly_campaign_budget=30), bootstrap_iterations=4)
    customer = lookup_customer(data, "101", view["recommendations"])
    assert customer is not None
    assert customer["predicted_probability"] == pytest.approx(0.9)
    assert customer["predicted_class"] == 1
    assert customer["last_90_day_spend"] == pytest.approx(100.0)
    assert customer["total_quantity"] == pytest.approx(2.0)
    assert set(customer["policies"]) == {"heuristic", "churn_only", "expected_value"}


def test_percentage_budget_sets_common_customer_cap() -> None:
    view = calculate_campaign_view(synthetic_data(), CampaignConfig("percentage", targeting_percentage=50), bootstrap_iterations=4)
    assert view["results"]["maximum_customer_count"].eq(2).all()
    assert view["results"]["selected_customers"].le(2).all()


def test_fixed_budget_caps_campaign_customers() -> None:
    view = calculate_campaign_view(synthetic_data(), CampaignConfig("fixed", quarterly_campaign_budget=30), bootstrap_iterations=4)
    assert view["results"]["maximum_customer_count"].eq(2).all()
    assert view["results"]["campaign_expenditure"].le(30).all()


def test_budget_change_recalculates_selected_customers_without_model_training(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.churn_models as churn_models

    def unexpected_training(*args: object, **kwargs: object) -> None:
        raise AssertionError("campaign recalculation must not train a model")

    monkeypatch.setattr(churn_models, "train_models", unexpected_training)
    data = synthetic_data()
    small = calculate_campaign_view(data, CampaignConfig("fixed", quarterly_campaign_budget=15), bootstrap_iterations=4)
    larger = calculate_campaign_view(data, CampaignConfig("fixed", quarterly_campaign_budget=60), bootstrap_iterations=4)
    assert small["results"]["maximum_customer_count"].eq(1).all()
    assert larger["results"]["maximum_customer_count"].eq(4).all()
    assert larger["results"]["selected_customers"].sum() > small["results"]["selected_customers"].sum()


def test_save_rate_and_margin_recalculate_profit_and_recommendation() -> None:
    data = synthetic_data()
    config = CampaignConfig("percentage", targeting_percentage=50, save_rate=0.2, gross_margin=0.2)
    lower = calculate_campaign_view(data, config, bootstrap_iterations=4)
    higher = calculate_campaign_view(data, CampaignConfig("percentage", targeting_percentage=50, save_rate=0.8, gross_margin=0.8), bootstrap_iterations=4)
    assert not lower["results"]["estimated_net_profit"].equals(higher["results"]["estimated_net_profit"])
    assert higher["intervals"]["upper_95pct"].max() >= lower["intervals"]["upper_95pct"].max()
    assert isinstance(higher["business_recommendation"], str)
    assert len(higher["business_recommendation"].split(". ")) == 3


def test_policy_bootstrap_and_heatmap_integration() -> None:
    view = calculate_campaign_view(synthetic_data(), CampaignConfig("percentage", targeting_percentage=50), bootstrap_iterations=5)
    assert set(view["results"]["policy"]) == {"heuristic", "churn_only", "expected_value"}
    assert set(view["intervals"]["policy"]) == {"heuristic", "churn_only", "expected_value"}
    assert set(view["profit_grids"]) == {"heuristic", "churn_only", "expected_value"}
    assert all(grid.shape == (11, 13) for grid in view["profit_grids"].values())


@pytest.mark.parametrize("config", [
    {"budget_mode": "percentage", "targeting_percentage": -1},
    {"budget_mode": "percentage", "targeting_percentage": 101},
    {"budget_mode": "fixed", "quarterly_campaign_budget": -10},
    {"budget_mode": "fixed", "quarterly_campaign_budget": 10, "retention_cost_per_customer": 0},
])
def test_invalid_campaign_inputs_are_rejected(config: dict) -> None:
    with pytest.raises(ValueError):
        CampaignConfig(**config)
