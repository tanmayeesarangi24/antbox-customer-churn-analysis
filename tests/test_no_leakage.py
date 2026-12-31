from __future__ import annotations

import pandas as pd
import pytest

from src.backtesting import PREDICTIVE_FEATURE_COLUMNS, build_backtest_snapshots


def covered_transactions() -> pd.DataFrame:
    dates = [
        "2009-12-03", "2010-01-15", "2010-06-01", "2010-07-15",
        "2010-12-01", "2011-01-15", "2011-06-01", "2011-08-30",
    ]
    return pd.DataFrame({
        "customer_id": [1, 1, 1, 1, 1, 1, 1, 1],
        "invoice_no": [f"I{i}" for i in range(len(dates))],
        "invoice_date": pd.to_datetime(dates),
        "quantity": [1] * len(dates),
        "line_revenue": [10.0] * len(dates),
    })


def test_snapshot_coverage_chronology_and_identifier_audits():
    snapshots, audits = build_backtest_snapshots(covered_transactions())
    assert len(audits) == 3
    assert snapshots["snapshot_role"].value_counts().to_dict() == {"training": 2, "final_test": 1}
    assert not snapshots.duplicated(["snapshot_date", "customer_id"]).any()
    for audit in audits:
        assert audit["coverage_check"]
        assert audit["feature_cutoff_check"]
        assert audit["feature_outcome_disjoint_check"]
        assert audit["customer_id_not_predictive_check"]
        assert audit["max_feature_timestamp"] is None or audit["max_feature_timestamp"] < audit["cutoff"]
        assert set(PREDICTIVE_FEATURE_COLUMNS).isdisjoint({"customer_id"})
    assert all(audit["training_before_final_test_check"] for audit in audits)
    assert all(audit["outcome_windows_nonoverlap_check"] for audit in audits)
    assert audits[0]["outcome_end_exclusive"] < audits[2]["cutoff"]
    assert audits[1]["outcome_end_exclusive"] < audits[2]["cutoff"]


def test_unsupported_dataset_coverage_is_rejected():
    too_short = covered_transactions().query("invoice_date < '2010-04-01'")
    with pytest.raises(ValueError, match="coverage does not support cutoff"):
        build_backtest_snapshots(too_short)


def test_snapshot_configuration_requires_exactly_one_final_test():
    training_only = (
        (pd.Timestamp("2010-06-01"), "training"),
        (pd.Timestamp("2010-12-01"), "training"),
    )
    two_final_tests = (
        (pd.Timestamp("2010-06-01"), "training"),
        (pd.Timestamp("2010-12-01"), "final_test"),
        (pd.Timestamp("2011-06-01"), "final_test"),
    )
    with pytest.raises(ValueError, match="exactly one 'final_test'.*found 0"):
        build_backtest_snapshots(covered_transactions(), training_only)
    with pytest.raises(ValueError, match="exactly one 'final_test'.*found 2"):
        build_backtest_snapshots(covered_transactions(), two_final_tests)


def test_training_outcome_must_end_by_final_test_cutoff():
    cutoffs = (
        (pd.Timestamp("2010-06-01"), "training"),
        (pd.Timestamp("2010-08-01"), "final_test"),
    )
    with pytest.raises(ValueError, match="Training snapshot.*after final-test cutoff"):
        build_backtest_snapshots(covered_transactions(), cutoffs)


def test_all_outcome_windows_must_be_pairwise_non_overlapping():
    cutoffs = (
        (pd.Timestamp("2010-06-01"), "training"),
        (pd.Timestamp("2010-07-01"), "training"),
        (pd.Timestamp("2010-12-01"), "final_test"),
    )
    with pytest.raises(ValueError, match="Outcome windows overlap.*2010-06-01.*2010-07-01"):
        build_backtest_snapshots(covered_transactions(), cutoffs)


def test_unknown_snapshot_role_is_rejected():
    cutoffs = (
        (pd.Timestamp("2010-06-01"), "train"),
        (pd.Timestamp("2010-12-01"), "training"),
        (pd.Timestamp("2011-06-01"), "final_test"),
    )
    with pytest.raises(ValueError, match="Unsupported snapshot role.*'train'"):
        build_backtest_snapshots(covered_transactions(), cutoffs)

