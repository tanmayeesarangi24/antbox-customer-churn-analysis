from __future__ import annotations

import pandas as pd
import pytest

from src.data_cleaning import clean_transactions, standardise_transactions
from src.customer_features import build_customer_features


def sample_rows() -> pd.DataFrame:
    return pd.DataFrame({
        "Invoice": ["10001", "10001", "C10002", "10003", "10004", "10005", "10006", "10007", "10008", "10009", "10010", "10011"],
        "StockCode": ["A"] * 12,
        "Description": ["item"] * 12,
        "Quantity": [2, 2, 1, -2, 0, 1, 1, 1, 1, 1, 1, 1],
        "InvoiceDate": ["2010-01-01"] * 12,
        "Price": [5, 5, 5, 5, 5, 0, 5, 5, 5, 5, 5, 5],
        "Customer ID": [10, 10, 10, 11, 12, 13, None, 14, 15, 16, 17, 18],
        "Country": ["UK", "UK", "UK", "France", "US", "UK", "UK", "UK", "UK", "UK", "UK", "UK"],
    })


def test_standardise_columns_types_and_dates():
    result = standardise_transactions(sample_rows().iloc[[0]])
    assert "invoice_no" in result
    assert "unit_price" in result
    assert pd.api.types.is_datetime64_any_dtype(result["invoice_date"])
    assert str(result["customer_id"].dtype) == "Int64"


def test_cleaning_exclusions_are_exclusive_and_duplicates_removed_once():
    cleaned, audit = clean_transactions(sample_rows())
    excluded = audit["exclusions"]
    assert excluded["exact_duplicates"] == 1
    assert excluded["cancelled_invoices"] == 1
    assert excluded["returns_negative_quantity"] == 1
    assert excluded["invalid_or_zero_quantity"] == 1
    assert excluded["invalid_or_zero_price"] == 1
    assert excluded["missing_customer_id"] == 1
    assert excluded["retained_purchase_rows"] == 6
    assert sum(excluded.values()) == len(sample_rows())
    assert not cleaned["invoice_no"].str.startswith("C").any()
    assert (cleaned["quantity"] > 0).all()
    assert (cleaned["unit_price"] > 0).all()


def test_revenue_and_customer_aggregation():
    cleaned, _ = clean_transactions(sample_rows())
    assert cleaned.loc[cleaned["invoice_no"] == "10001", "line_revenue"].iloc[0] == 10
    features = build_customer_features(cleaned)
    assert features["customer_id"].is_unique
    assert len(features) == 6
    customer = features.loc[features["customer_id"] == 10].iloc[0]
    assert customer["total_net_spend"] == 10
    assert customer["total_quantity"] == 2
    assert customer["unique_invoice_count"] == 1
    assert customer["purchase_line_count"] == 1
    assert pd.Timestamp(customer["first_purchase_date"]) == pd.Timestamp("2010-01-01")


def test_duplicate_key_with_conflicting_row_is_not_removed():
    frame = sample_rows().iloc[[0]].copy()
    conflicting = frame.copy()
    conflicting["Quantity"] = 3
    cleaned, audit = clean_transactions(pd.concat([frame, conflicting], ignore_index=True))
    assert audit["exclusions"]["exact_duplicates"] == 0
    assert len(cleaned) == 2
    assert cleaned["line_revenue"].sum() == 25


def test_unparsable_quantity_and_nonpositive_prices_are_excluded():
    frame = pd.concat([sample_rows().iloc[[0]]] * 3, ignore_index=True)
    frame["Quantity"] = ["not-a-number", 2, 2]
    frame["Price"] = [5, -1, 0]
    cleaned, audit = clean_transactions(frame)
    assert cleaned.empty
    assert audit["exclusions"]["invalid_or_zero_quantity"] == 1
    assert audit["exclusions"]["invalid_or_zero_price"] == 2


def test_missing_required_columns_fails_clearly():
    with pytest.raises(ValueError, match="missing required columns"):
        standardise_transactions(pd.DataFrame({"Quantity": [1]}))
