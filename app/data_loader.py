"""Validated loading and customer lookup helpers for the Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILES = {
    "snapshots": Path("data/processed/backtest_snapshots.csv"),
    "transactions": Path("data/processed/cleaned_transactions.csv"),
    "model_metrics": Path("outputs/model_metrics.csv"),
    "model_predictions": Path("outputs/model_predictions.csv"),
}


def load_project_data(project_root: Path = PROJECT_ROOT) -> dict[str, pd.DataFrame]:
    """Load required Part B/C inputs and fail clearly if any are unavailable."""
    result: dict[str, pd.DataFrame] = {}
    for name, relative_path in DATA_FILES.items():
        path = project_root / relative_path
        if not path.is_file():
            raise FileNotFoundError(
                f"Required {name.replace('_', ' ')} file is missing: {path}. "
                "Run the Part A-D pipeline from the project root first."
            )
        result[name] = pd.read_csv(path)

    snapshots = result["snapshots"]
    transactions = result["transactions"]
    metrics = result["model_metrics"]
    predictions = result["model_predictions"]
    required = {
        "snapshots": {"snapshot_date", "snapshot_role", "customer_id", "churn_90d"},
        "transactions": {"customer_id", "invoice_date", "line_revenue"},
        "model_metrics": {
            "snapshot_date", "snapshot_role", "model_name", "precision", "recall", "f1",
            "average_precision", "roc_auc", "brier_score",
        },
        "model_predictions": {
            "customer_id", "snapshot_date", "snapshot_role", "model_name",
            "predicted_churn", "predicted_probability",
        },
    }
    for name, columns in required.items():
        missing = columns.difference(result[name].columns)
        if missing:
            raise ValueError(f"The {name.replace('_', ' ')} file is missing columns: {', '.join(sorted(missing))}.")

    for frame, columns in (
        (snapshots, ["snapshot_date"]), (transactions, ["invoice_date"]),
        (metrics, ["snapshot_date"]), (predictions, ["snapshot_date"]),
    ):
        for column in columns:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    if snapshots["snapshot_date"].isna().any() or predictions["snapshot_date"].isna().any():
        raise ValueError("Snapshot dates contain invalid values.")
    if transactions["invoice_date"].isna().any():
        raise ValueError("Cleaned transactions contain invalid invoice dates.")
    return result


def lookup_customer(
    data: dict[str, pd.DataFrame], customer_id: int | str, recommendations: pd.DataFrame
) -> dict[str, Any] | None:
    """Return actual final-snapshot and campaign data, or None for an unknown ID."""
    try:
        numeric_id = int(str(customer_id).strip())
    except (TypeError, ValueError):
        return None

    cutoff = pd.Timestamp("2011-06-01")
    snapshots = data["snapshots"]
    snapshot = snapshots.loc[
        pd.to_datetime(snapshots["snapshot_date"]).dt.normalize().eq(cutoff)
        & snapshots["snapshot_role"].eq("final_test")
        & pd.to_numeric(snapshots["customer_id"], errors="coerce").eq(numeric_id)
    ]
    if snapshot.empty:
        return None
    row = snapshot.iloc[0]
    prediction_rows = data["model_predictions"]
    prediction = prediction_rows.loc[
        pd.to_datetime(prediction_rows["snapshot_date"]).dt.normalize().eq(cutoff)
        & prediction_rows["snapshot_role"].eq("final_test")
        & prediction_rows["model_name"].eq("logistic_regression")
        & pd.to_numeric(prediction_rows["customer_id"], errors="coerce").eq(numeric_id)
    ]
    if len(prediction) != 1:
        raise ValueError(f"Expected one saved Logistic Regression prediction for customer {numeric_id}.")

    recs = recommendations.loc[pd.to_numeric(recommendations["customer_id"], errors="coerce").eq(numeric_id)]
    by_policy: dict[str, dict[str, Any]] = {}
    for policy in ("heuristic", "churn_only", "expected_value"):
        matches = recs.loc[recs["selected_policy"].eq(policy)]
        if len(matches) != 1:
            raise ValueError(f"Expected one current {policy} recommendation for customer {numeric_id}.")
        item = matches.iloc[0]
        by_policy[policy] = {
            "rank": int(item["customer_rank"]),
            "selected": item["selection_status"] == "selected",
            "score": float(item["policy_score"]),
        }
    selected_policy = next((p for p in ("expected_value", "churn_only", "heuristic") if by_policy[p]["selected"]), None)
    expected_value = float(recs.loc[recs["selected_policy"].eq("expected_value"), "expected_net_value"].iloc[0])
    return {
        "customer_id": numeric_id,
        "predicted_probability": float(prediction.iloc[0]["predicted_probability"]),
        "predicted_class": int(prediction.iloc[0]["predicted_churn"]),
        "recency_days": int(row["recency_days"]),
        "frequency": int(row["frequency_invoice_count"]),
        "monetary_spend": float(row["monetary_spend"]),
        "last_90_day_spend": float(recs.loc[recs["selected_policy"].eq("expected_value"), "last_90_day_spend"].iloc[0]),
        "total_quantity": float(row["total_quantity"]),
        "average_order_value": float(row["average_order_value"]),
        "expected_net_value": expected_value,
        "policies": by_policy,
        "selected_policy": selected_policy,
        "included_current_budget": any(item["selected"] for item in by_policy.values()),
        "observed_churn": int(row["churn_90d"]),
    }
