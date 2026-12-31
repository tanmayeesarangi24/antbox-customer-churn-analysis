"""Generate all-history descriptive customer summaries from cleaned purchases."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "cleaned_transactions.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "customer_features.csv"


def build_customer_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned positive purchase lines to exactly one row per customer."""
    required = {"customer_id", "invoice_no", "invoice_date", "quantity", "line_revenue"}
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f"Cleaned transactions are missing columns: {', '.join(sorted(missing))}")
    valid = transactions.dropna(subset=["customer_id", "invoice_no", "invoice_date"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=[
            "customer_id", "total_net_spend", "total_quantity", "unique_invoice_count",
            "first_purchase_date", "last_purchase_date", "purchase_line_count",
        ])
    features = valid.groupby("customer_id", as_index=False, sort=True).agg(
        total_net_spend=("line_revenue", "sum"),
        total_quantity=("quantity", "sum"),
        unique_invoice_count=("invoice_no", "nunique"),
        first_purchase_date=("invoice_date", "min"),
        last_purchase_date=("invoice_date", "max"),
        purchase_line_count=("invoice_no", "size"),
    )
    if features["customer_id"].duplicated().any():
        raise AssertionError("Customer aggregation did not produce unique customer IDs.")
    return features


def write_customer_features(
    transactions: pd.DataFrame | None = None,
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
) -> pd.DataFrame:
    """Build and save customer features, reading cleaned CSV if not passed."""
    if transactions is None:
        if not input_path.is_file():
            raise FileNotFoundError(f"Cleaned transaction file not found: {input_path}")
        transactions = pd.read_csv(input_path, parse_dates=["invoice_date"])
    features = build_customer_features(transactions)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"Saved {len(features):,} customer summaries: {output_path}")
    return features
