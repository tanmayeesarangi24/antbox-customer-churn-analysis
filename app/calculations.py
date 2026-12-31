"""Application orchestration around the Part D business calculation functions."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.targeting import (
    POLICIES,
    CampaignConfig,
    bootstrap_profit_intervals,
    build_business_recommendation,
    build_customer_recommendations,
    calculate_profit_grid,
    evaluate_policy_results,
    prepare_targeting_population,
)


def calculate_campaign_view(
    data: dict[str, pd.DataFrame], config: CampaignConfig, bootstrap_iterations: int = 1000
) -> dict[str, Any]:
    """Recalculate policy outputs for active assumptions without fitting models."""
    snapshots = data["snapshots"]
    transactions = data["transactions"]
    predictions = data["model_predictions"]
    final_labels = snapshots.loc[
        pd.to_datetime(snapshots["snapshot_date"]).dt.normalize().eq(pd.Timestamp("2011-06-01"))
        & snapshots["snapshot_role"].eq("final_test"),
        ["customer_id", "churn_90d"],
    ].copy()
    if final_labels.empty:
        raise ValueError("The June 2011 final-test labels are unavailable; rerun Part B before opening the dashboard.")

    population = prepare_targeting_population(snapshots, transactions, predictions, config)
    recommendations = build_customer_recommendations(population, config)
    results = evaluate_policy_results(recommendations, population, final_labels, config)
    intervals = bootstrap_profit_intervals(
        population, final_labels, results, config, iterations=bootstrap_iterations, random_seed=42
    )
    labels = final_labels.rename(columns={"churn_90d": "observed_churn"})
    selected_by_policy: dict[str, pd.DataFrame] = {}
    grids: dict[str, pd.DataFrame] = {}
    for policy in POLICIES:
        selected = recommendations.loc[
            recommendations["selected_policy"].eq(policy)
            & recommendations["selection_status"].eq("selected")
        ].copy()
        selected_by_policy[policy] = selected.merge(labels, on="customer_id", validate="one_to_one")
        grids[policy] = calculate_profit_grid(
            selected_by_policy[policy],
            [value / 100 for value in range(0, 51, 5)],
            [value / 100 for value in range(0, 61, 5)],
            config.retention_cost_per_customer,
        )
    return {
        "population": population,
        "recommendations": recommendations,
        "results": results,
        "intervals": intervals,
        "selected_by_policy": selected_by_policy,
        "profit_grids": grids,
        "business_recommendation": build_business_recommendation(results),
    }
