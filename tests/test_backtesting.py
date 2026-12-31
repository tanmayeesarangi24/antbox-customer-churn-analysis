from __future__ import annotations

import pandas as pd

from src.backtesting import PREDICTIVE_FEATURE_COLUMNS, build_snapshot


def transactions() -> pd.DataFrame:
    return pd.DataFrame({
        "customer_id": [1, 1, 1, 2, 2],
        "invoice_no": ["old", "lower", "at-cutoff", "last-feature", "at-outcome-end"],
        "invoice_date": pd.to_datetime([
            "2019-09-02", "2019-09-03", "2020-03-01", "2020-02-29", "2020-05-30"
        ]),
        "quantity": [9, 2, 1, 3, 1],
        "line_revenue": [90.0, 20.0, 10.0, 30.0, 10.0],
    })


def test_half_open_windows_features_and_90_day_labels():
    snapshot, audit = build_snapshot(transactions(), "2020-03-01", "training")
    assert snapshot["customer_id"].tolist() == [1, 2]
    one = snapshot.set_index("customer_id").loc[1]
    two = snapshot.set_index("customer_id").loc[2]
    assert one["monetary_spend"] == 20
    assert one["total_quantity"] == 2
    assert one["frequency_invoice_count"] == 1
    assert one["recency_days"] == 180
    assert one["churn_90d"] == 0  # purchase exactly at cutoff is outcome-only
    assert two["churn_90d"] == 1  # purchase exactly at end is outside the outcome
    assert audit["max_feature_timestamp"] < audit["cutoff"]
    assert audit["feature_outcome_disjoint_check"]
    assert "customer_id" not in PREDICTIVE_FEATURE_COLUMNS


def test_features_are_independent_of_future_transactions():
    base = transactions().query("invoice_no not in ['at-cutoff', 'at-outcome-end']").copy()
    future_purchase = pd.DataFrame({
        "customer_id": [2],
        "invoice_no": ["future-in-window"],
        "invoice_date": pd.to_datetime(["2020-04-15"]),
        "quantity": [4],
        "line_revenue": [40.0],
    })
    with_future = pd.concat([base, future_purchase], ignore_index=True)
    before, _ = build_snapshot(base, "2020-03-01", "training")
    after, _ = build_snapshot(with_future, "2020-03-01", "training")
    columns = ["customer_id", *PREDICTIVE_FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(before[columns], after[columns])
    customer_before = before.set_index("customer_id").loc[2]
    customer_after = after.set_index("customer_id").loc[2]
    assert customer_before["churn_90d"] == 1
    assert customer_after["churn_90d"] == 0

