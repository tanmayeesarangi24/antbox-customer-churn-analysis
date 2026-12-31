from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.targeting import (
    POLICIES,
    CampaignConfig,
    bootstrap_profit_intervals,
    build_business_recommendation,
    build_customer_recommendations,
    calculate_expected_net_value,
    calculate_profit_grid,
    evaluate_policy_results,
    prepare_targeting_population,
    rank_and_select_customers,
)


def config_percentage(percent: float = 50, cost: float = 10) -> CampaignConfig:
    return CampaignConfig(
        budget_mode="percentage", targeting_percentage=percent,
        retention_cost_per_customer=cost, save_rate=0.5, gross_margin=0.2,
    )


def sample_population() -> pd.DataFrame:
    return pd.DataFrame({
        "customer_id": [1, 2, 3, 4],
        "snapshot_date": pd.Timestamp("2011-06-01"),
        "recency_days": [100, 80, 80, 30],
        "predicted_probability": [0.9, 0.9, 0.8, 0.1],
        "last_90_day_spend": [100.0, 1000.0, 500.0, 200.0],
        "expected_net_value": [-8.25, 52.5, 15.0, -13.5],
    })


def test_last_90_day_spend_uses_only_pre_cutoff_transactions_and_ignores_labels():
    snapshots = pd.DataFrame({
        "snapshot_date": pd.to_datetime(["2011-06-01", "2011-06-01"]),
        "snapshot_role": ["final_test", "final_test"],
        "customer_id": [1, 2],
        "recency_days": [10, 50],
        "churn_90d": [1, 0],
    })
    transactions = pd.DataFrame({
        "customer_id": [1, 1, 1, 1, 2],
        "invoice_date": pd.to_datetime([
            "2011-03-02", "2011-03-03", "2011-05-31", "2011-06-01", "2011-07-01"
        ]),
        "line_revenue": [100.0, 10.0, 5.0, 1000.0, 500.0],
    })
    predictions = pd.DataFrame({
        "snapshot_date": pd.to_datetime(["2011-06-01", "2011-06-01"]),
        "snapshot_role": ["final_test", "final_test"],
        "customer_id": [1, 2],
        "model_name": ["logistic_regression", "logistic_regression"],
        "predicted_probability": [0.8, 0.2],
        "actual_churn": [1, 0],
    })
    config = CampaignConfig("percentage", targeting_percentage=50)
    result = prepare_targeting_population(snapshots, transactions, predictions, config)
    assert result.set_index("customer_id").loc[1, "last_90_day_spend"] == 15
    assert result.set_index("customer_id").loc[2, "last_90_day_spend"] == 0
    assert "churn_90d" not in result.columns
    assert "actual_churn" not in result.columns
    changed_outcomes = snapshots.assign(churn_90d=[0, 1])
    changed_predictions = predictions.assign(actual_churn=[0, 1])
    same = prepare_targeting_population(changed_outcomes, transactions, changed_predictions, config)
    pd.testing.assert_frame_equal(result, same)


def test_expected_net_value_formula_and_invalid_probabilities():
    config = CampaignConfig("percentage", targeting_percentage=50, retention_cost_per_customer=15,
                            save_rate=0.25, gross_margin=0.30)
    assert calculate_expected_net_value(1.0, 1000.0, config) == pytest.approx(60.0)
    assert calculate_expected_net_value(0.8, 100.0, config) == pytest.approx(-9.0)
    with pytest.raises(ValueError, match="probabilities.*between 0 and 1"):
        calculate_expected_net_value(1.1, 100, config)


def test_policy_rankings_and_positive_expected_value_restriction():
    population = sample_population()
    config = config_percentage()
    heuristic = rank_and_select_customers(population, "heuristic", config)
    churn_only = rank_and_select_customers(population, "churn_only", config)
    expected_value = rank_and_select_customers(population, "expected_value", config)
    assert heuristic.loc[heuristic.selection_status.eq("selected"), "customer_id"].tolist() == [1, 2]
    assert churn_only.loc[churn_only.selection_status.eq("selected"), "customer_id"].tolist() == [1, 2]
    chosen_ev = expected_value.loc[expected_value.selection_status.eq("selected")]
    assert chosen_ev["customer_id"].tolist() == [2, 3]
    assert (chosen_ev["expected_net_value"] > 0).all()
    assert set(expected_value["selected_policy"]) == {"expected_value"}


def test_policy_ties_break_by_customer_id_deterministically():
    tied = pd.DataFrame({
        "customer_id": [9, 2, 5], "recency_days": [90, 90, 90],
        "predicted_probability": [0.7, 0.7, 0.7], "expected_net_value": [10.0, 10.0, 10.0],
    })
    config = CampaignConfig("fixed", quarterly_campaign_budget=10, retention_cost_per_customer=10)
    for policy in POLICIES:
        first = rank_and_select_customers(tied, policy, config)
        second = rank_and_select_customers(tied.sample(frac=1, random_state=9), policy, config)
        assert first.loc[first.selection_status.eq("selected"), "customer_id"].tolist() == [2]
        assert second.loc[second.selection_status.eq("selected"), "customer_id"].tolist() == [2]


def test_percentage_fixed_zero_and_insufficient_budget_caps():
    population_size = 23
    assert CampaignConfig("percentage", targeting_percentage=10).maximum_customer_count(population_size) == 2
    assert CampaignConfig("percentage", targeting_percentage=100).maximum_customer_count(population_size) == 23
    assert CampaignConfig("fixed", quarterly_campaign_budget=5000, retention_cost_per_customer=15).maximum_customer_count(1000) == 333
    assert CampaignConfig("fixed", quarterly_campaign_budget=0).maximum_customer_count(100) == 0
    assert CampaignConfig("fixed", quarterly_campaign_budget=14, retention_cost_per_customer=15).maximum_customer_count(100) == 0


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"budget_mode": "other", "targeting_percentage": 10}, "budget_mode"),
        ({"budget_mode": "percentage", "targeting_percentage": 101}, "between 0 and 100"),
        ({"budget_mode": "percentage", "targeting_percentage": -1}, "between 0 and 100"),
        ({"budget_mode": "fixed", "quarterly_campaign_budget": -1}, "nonnegative"),
        ({"budget_mode": "fixed", "quarterly_campaign_budget": 10, "retention_cost_per_customer": 0}, "greater than zero"),
        ({"budget_mode": "percentage", "targeting_percentage": 10, "save_rate": 1.1}, "save_rate"),
        ({"budget_mode": "percentage", "targeting_percentage": 10, "gross_margin": -0.1}, "gross_margin"),
    ],
)
def test_campaign_assumptions_are_validated(kwargs, message):
    with pytest.raises(ValueError, match=message):
        CampaignConfig(**kwargs)


def test_policies_never_exceed_shared_budget_and_zero_budget_selects_nobody():
    population = sample_population()
    config = CampaignConfig("fixed", quarterly_campaign_budget=20, retention_cost_per_customer=10)
    recommendations = build_customer_recommendations(population, config)
    for policy in POLICIES:
        selected = recommendations.loc[
            recommendations.selected_policy.eq(policy) & recommendations.selection_status.eq("selected")
        ]
        assert len(selected) <= config.maximum_customer_count(len(population))
        assert len(selected) * config.retention_cost_per_customer <= config.quarterly_campaign_budget
    zero = CampaignConfig("fixed", quarterly_campaign_budget=0)
    assert not build_customer_recommendations(population, zero).selection_status.eq("selected").any()


def test_retrospective_profit_only_counts_selected_observed_churn_as_saveable():
    population = sample_population()
    config = config_percentage()
    recommendations = build_customer_recommendations(population, config)
    labels = pd.DataFrame({"customer_id": [1, 2, 3, 4], "churn_90d": [1, 0, 1, 0]})
    results = evaluate_policy_results(recommendations, population, labels, config).set_index("policy")
    ev = results.loc["expected_value"]
    assert ev["selected_customers"] == 2
    assert ev["observed_churn_customers"] == 1
    assert ev["observed_non_churn_customers"] == 1
    assert ev["estimated_retained_customers"] == 0.5
    assert ev["estimated_retained_revenue"] == 250
    assert ev["estimated_gross_margin"] == 50
    assert ev["campaign_expenditure"] == 20
    assert ev["estimated_net_profit"] == 30
    assert results["eligible_customers"].eq(4).all()


def test_business_recommendation_has_exactly_three_data_based_sentences():
    population = sample_population()
    config = config_percentage()
    recs = build_customer_recommendations(population, config)
    labels = pd.DataFrame({"customer_id": [1, 2, 3, 4], "churn_90d": [1, 0, 1, 0]})
    results = evaluate_policy_results(recs, population, labels, config)
    recommendation = build_business_recommendation(results)
    assert len([part for part in recommendation.split(". ") if part]) == 3
    assert "estimated net profit" in recommendation
    assert "campaign expenditure" in recommendation


def test_bootstrap_is_reproducible_and_preserves_budget_and_positive_value_rule():
    population = sample_population()
    config = config_percentage()
    recommendations = build_customer_recommendations(population, config)
    labels = pd.DataFrame({"customer_id": [1, 2, 3, 4], "churn_90d": [1, 0, 1, 0]})
    results = evaluate_policy_results(recommendations, population, labels, config)
    first = bootstrap_profit_intervals(population, labels, results, config, iterations=40, random_seed=7)
    second = bootstrap_profit_intervals(population, labels, results, config, iterations=40, random_seed=7)
    pd.testing.assert_frame_equal(first, second)
    assert first["bootstrap_iterations"].eq(40).all()
    assert first["lower_95pct"].le(first["upper_95pct"]).all()
    assert first["point_estimated_net_profit"].notna().all()


def test_break_even_grid_uses_selected_churn_spend_and_cost():
    selected = pd.DataFrame({
        "observed_churn": [1, 0], "last_90_day_spend": [100.0, 1000.0]
    })
    grid = calculate_profit_grid(selected, [0.5], [0.2, 0.4], retention_cost_per_customer=10)
    assert grid.loc[0.5, 0.2] == pytest.approx(-10.0)
    assert grid.loc[0.5, 0.4] == pytest.approx(0.0)


def test_prospective_ranking_rejects_outcome_labels():
    population = sample_population().assign(churn_90d=[1, 0, 1, 0])
    with pytest.raises(ValueError, match="Outcome labels are not allowed"):
        rank_and_select_customers(population, "heuristic", config_percentage())

