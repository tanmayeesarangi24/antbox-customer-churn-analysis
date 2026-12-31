"""Build leakage-safe temporal churn snapshots from cleaned transactions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "cleaned_transactions.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "backtest_snapshots.csv"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "leakage_audit.md"

SNAPSHOTS = (
    (pd.Timestamp("2010-06-01"), "training"),
    (pd.Timestamp("2010-12-01"), "training"),
    (pd.Timestamp("2011-06-01"), "final_test"),
)
FEATURE_LOOKBACK_DAYS = 180
OUTCOME_DAYS = 90
PREDICTIVE_FEATURE_COLUMNS = (
    "recency_days",
    "frequency_invoice_count",
    "monetary_spend",
    "total_quantity",
    "average_order_value",
)


def build_snapshot(
    transactions: pd.DataFrame,
    cutoff: pd.Timestamp | str,
    snapshot_role: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create one customer snapshot using disjoint feature and outcome windows."""
    required = {"customer_id", "invoice_no", "invoice_date", "quantity", "line_revenue"}
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f"Cleaned transactions are missing columns: {', '.join(sorted(missing))}")
    cutoff = pd.Timestamp(cutoff)
    feature_start = cutoff - pd.Timedelta(days=FEATURE_LOOKBACK_DAYS)
    outcome_end = cutoff + pd.Timedelta(days=OUTCOME_DAYS)
    data = transactions.reset_index(drop=True).copy()
    data["invoice_date"] = pd.to_datetime(data["invoice_date"], errors="coerce")
    data = data.dropna(subset=["customer_id", "invoice_no", "invoice_date"])

    feature_mask = (data["invoice_date"] >= feature_start) & (data["invoice_date"] < cutoff)
    outcome_mask = (data["invoice_date"] >= cutoff) & (data["invoice_date"] < outcome_end)
    feature_rows = data.loc[feature_mask].copy()
    outcome_rows = data.loc[outcome_mask].copy()
    if not feature_rows.empty and not feature_rows["invoice_date"].lt(cutoff).all():
        raise AssertionError("Feature snapshot contains a transaction at or after its cutoff.")
    if not outcome_rows.empty and not outcome_rows["invoice_date"].ge(cutoff).all():
        raise AssertionError("Outcome rows contain a transaction before their cutoff.")
    if set(feature_rows.index).intersection(outcome_rows.index):
        raise AssertionError("Feature and outcome windows contain an overlapping transaction row.")

    features = feature_rows.groupby("customer_id", as_index=False, sort=True).agg(
        last_purchase_date=("invoice_date", "max"),
        frequency_invoice_count=("invoice_no", "nunique"),
        monetary_spend=("line_revenue", "sum"),
        total_quantity=("quantity", "sum"),
    )
    features["recency_days"] = (cutoff - features["last_purchase_date"]).dt.days
    features["average_order_value"] = features["monetary_spend"] / features["frequency_invoice_count"]
    features = features.drop(columns="last_purchase_date")
    outcome_customers = set(outcome_rows["customer_id"].unique())
    features["churn_90d"] = (~features["customer_id"].isin(outcome_customers)).astype("int8")
    features.insert(0, "snapshot_role", snapshot_role)
    features.insert(0, "snapshot_date", cutoff)
    features = features[
        ["snapshot_date", "customer_id", "snapshot_role", *PREDICTIVE_FEATURE_COLUMNS, "churn_90d"]
    ].sort_values("customer_id", kind="stable").reset_index(drop=True)

    if "customer_id" in PREDICTIVE_FEATURE_COLUMNS:
        raise AssertionError("CustomerID must not be a predictive feature.")
    if features["customer_id"].duplicated().any():
        raise AssertionError("Snapshot has more than one row per customer.")
    if not features.empty and (features["recency_days"] < 0).any():
        raise AssertionError("A feature recency value is negative.")
    if not features.empty and not features["churn_90d"].isin([0, 1]).all():
        raise AssertionError("Churn label is not binary.")

    churn_count = int(features["churn_90d"].sum())
    eligible_count = len(features)
    non_churn_count = eligible_count - churn_count
    audit: dict[str, Any] = {
        "cutoff": cutoff,
        "snapshot_role": snapshot_role,
        "feature_start": feature_start,
        "feature_end_exclusive": cutoff,
        "outcome_start": cutoff,
        "outcome_end_exclusive": outcome_end,
        "feature_rows": len(feature_rows),
        "outcome_rows": len(outcome_rows),
        "max_feature_timestamp": feature_rows["invoice_date"].max() if len(feature_rows) else None,
        "min_outcome_timestamp": outcome_rows["invoice_date"].min() if len(outcome_rows) else None,
        "eligible_customers": eligible_count,
        "churn_count": churn_count,
        "churn_pct": 100 * churn_count / eligible_count if eligible_count else 0.0,
        "non_churn_count": non_churn_count,
        "non_churn_pct": 100 * non_churn_count / eligible_count if eligible_count else 0.0,
        "feature_cutoff_check": len(feature_rows) == 0 or feature_rows["invoice_date"].max() < cutoff,
        "feature_outcome_disjoint_check": not bool(set(feature_rows.index).intersection(outcome_rows.index)),
        "customer_id_not_predictive_check": "customer_id" not in PREDICTIVE_FEATURE_COLUMNS,
    }
    return features, audit


def build_backtest_snapshots(
    transactions: pd.DataFrame,
    cutoffs: tuple[tuple[pd.Timestamp, str], ...] = SNAPSHOTS,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Build requested snapshots and assert source coverage and chronology."""
    _validate_snapshot_configuration(cutoffs)
    if transactions.empty:
        raise ValueError("Cleaned transaction data is empty.")
    dates = pd.to_datetime(transactions["invoice_date"], errors="coerce").dropna()
    if dates.empty:
        raise ValueError("Cleaned transaction data contains no valid invoice dates.")
    source_min, source_max = dates.min(), dates.max()
    snapshots: list[pd.DataFrame] = []
    audits: list[dict[str, Any]] = []
    for cutoff, role in cutoffs:
        cutoff = pd.Timestamp(cutoff)
        feature_start = cutoff - pd.Timedelta(days=FEATURE_LOOKBACK_DAYS)
        outcome_end = cutoff + pd.Timedelta(days=OUTCOME_DAYS)
        coverage_ok = source_min <= feature_start and source_max >= outcome_end - pd.Timedelta(days=1)
        snapshot, audit = build_snapshot(transactions, cutoff, role)
        audit.update({
            "source_min": source_min,
            "source_max": source_max,
            "coverage_check": coverage_ok,
            "coverage_issue": "" if coverage_ok else (
                f"requested interval [{feature_start.date()}, {outcome_end.date()}) "
                f"is outside observed source coverage [{source_min.date()}, {source_max.date()}]"
            ),
        })
        if not coverage_ok:
            raise ValueError(f"Dataset coverage does not support cutoff {cutoff.date()}: {audit['coverage_issue']}")
        snapshots.append(snapshot)
        audits.append(audit)

    for audit in audits:
        audit["training_before_final_test_check"] = True
        audit["outcome_windows_nonoverlap_check"] = True

    result = pd.concat(snapshots, ignore_index=True)
    if result.duplicated(["snapshot_date", "customer_id"]).any():
        raise AssertionError("Backtest output contains duplicate customer snapshot rows.")
    return result, audits


def _validate_snapshot_configuration(
    cutoffs: tuple[tuple[pd.Timestamp, str], ...],
) -> None:
    """Validate explicit snapshot roles and temporal ordering without reordering."""
    supported_roles = {"training", "final_test"}
    invalid_roles = [(pd.Timestamp(cutoff).date(), role) for cutoff, role in cutoffs if role not in supported_roles]
    if invalid_roles:
        details = ", ".join(f"{cutoff}: {role!r}" for cutoff, role in invalid_roles)
        raise ValueError(f"Unsupported snapshot role(s): {details}. Use only 'training' or 'final_test'.")

    final_tests = [(pd.Timestamp(cutoff), role) for cutoff, role in cutoffs if role == "final_test"]
    if len(final_tests) != 1:
        raise ValueError(
            f"Snapshot configuration must contain exactly one 'final_test' snapshot; found {len(final_tests)}."
        )
    training = [(pd.Timestamp(cutoff), role) for cutoff, role in cutoffs if role == "training"]
    if not training:
        raise ValueError("Snapshot configuration must contain at least one 'training' snapshot.")

    final_test_cutoff = final_tests[0][0]
    for cutoff, _ in training:
        outcome_end = cutoff + pd.Timedelta(days=OUTCOME_DAYS)
        if outcome_end > final_test_cutoff:
            raise ValueError(
                f"Training snapshot at {cutoff.date()} has outcome window ending {outcome_end.date()}, "
                f"after final-test cutoff {final_test_cutoff.date()}."
            )

    windows = [
        (pd.Timestamp(cutoff), pd.Timestamp(cutoff) + pd.Timedelta(days=OUTCOME_DAYS), role)
        for cutoff, role in cutoffs
    ]
    for left_index, (left_start, left_end, left_role) in enumerate(windows):
        for right_start, right_end, right_role in windows[left_index + 1:]:
            if not (left_end <= right_start or right_end <= left_start):
                raise ValueError(
                    f"Outcome windows overlap for {left_role} snapshot {left_start.date()} "
                    f"[{left_start.date()}, {left_end.date()}) and {right_role} snapshot "
                    f"{right_start.date()} [{right_start.date()}, {right_end.date()})."
                )


def write_leakage_audit(audits: list[dict[str, Any]], path: Path = DEFAULT_REPORT) -> None:
    """Write actual executed coverage, class balance, and leakage check results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table_rows: list[str] = []
    checks: list[str] = []
    for audit in audits:
        total = audit["eligible_customers"]
        table_rows.append(
            f"| {audit['cutoff'].date()} | {audit['snapshot_role']} | "
            f"[{audit['feature_start'].date()}, {audit['feature_end_exclusive'].date()}) | "
            f"[{audit['outcome_start'].date()}, {audit['outcome_end_exclusive'].date()}) | "
            f"{total:,} | {audit['churn_count']:,} ({audit['churn_pct']:.2f}%) | "
            f"{audit['non_churn_count']:,} ({audit['non_churn_pct']:.2f}%) |"
        )
        max_feature = audit["max_feature_timestamp"].isoformat(sep=" ") if audit["max_feature_timestamp"] is not None else "No feature transactions"
        min_outcome = audit["min_outcome_timestamp"].isoformat(sep=" ") if audit["min_outcome_timestamp"] is not None else "No outcome transactions"
        checks.extend([
            f"- {audit['cutoff'].date()} feature rows end before cutoff: **{audit['feature_cutoff_check']}** "
            f"(max feature timestamp: `{max_feature}`; cutoff: `{audit['cutoff']}`)",
            f"- {audit['cutoff'].date()} feature/outcome rows are disjoint: **{audit['feature_outcome_disjoint_check']}** "
            f"(first outcome timestamp: `{min_outcome}`)",
            f"- {audit['cutoff'].date()} full window supported by observed coverage: **{audit['coverage_check']}** "
            f"(source coverage `{audit['source_min']}` to `{audit['source_max']}`)"
            + (f"; issue: {audit['coverage_issue']}" if audit["coverage_issue"] else ""),
        ])
    checks.extend([
        f"- Training outcome windows end by the final test cutoff: **{audits[0]['training_before_final_test_check']}**.",
        f"- All three outcome windows are pairwise non-overlapping: **{audits[0]['outcome_windows_nonoverlap_check']}**.",
        f"- CustomerID is excluded from predictive feature columns: **{audits[0]['customer_id_not_predictive_check']}**.",
    ])
    feature_columns_text = ", ".join(f"`{name}`" for name in PREDICTIVE_FEATURE_COLUMNS)
    body = f'''# Temporal Backtesting and Leakage Audit

Generated from the cleaned transactions by `src/backtesting.py`. Every result below was calculated during the pipeline run.

## Snapshot windows and class balance

Boundaries are half-open: features use `[cutoff - 180 days, cutoff)` and labels use `[cutoff, cutoff + 90 days)`. Thus a transaction exactly at a cutoff is outcome-only; a transaction exactly at the outcome end is outside that label window. Eligible customers have at least one cleaned purchase in the feature window.

| Cutoff | Role | Feature range | Outcome range | Eligible | Churn (count, %) | Non-churn (count, %) |
|---|---|---|---|---:|---:|---:|
{chr(10).join(table_rows)}

Coverage and boundary issues: each requested interval's start and end were checked against the minimum and maximum cleaned transaction timestamps. This confirms that the intervals fall within the observed overall date range; it does not prove that every individual date has complete transaction coverage. An interval outside the observed range stops output generation; no cutoff was silently moved.

## Feature construction

Each cutoff is aggregated independently from cleaned purchase rows in its own feature window. Predictive feature columns are {feature_columns_text}. CustomerID is retained only as an identifier. Average order value is feature-window purchase spend divided by distinct feature-window invoice count. `recency_days` uses Pandas `.dt.days`, so it is measured in whole elapsed days and discards any sub-day remainder.

Part A removes cancellation rows (C-prefixed invoice identifiers) and negative-quantity return rows. These are filtered as individual dated records; a cancellation or return dated after a cutoff cannot remove an earlier purchase from that cutoff's feature window. No all-history customer summary is used.

## Executed leakage checks

{chr(10).join(checks)}

The final snapshot is designated `final_test`. Its labels are retained for later final evaluation, but this stage performs no fitting, feature selection, threshold selection, or tuning. The two earlier snapshots are historical training data; final-test labels must not be used during those later decisions.

The churn label is a **90-day behavioural inactivity proxy**: `1` means no cleaned purchase in the following outcome window; `0` means at least one. It does not assert permanent customer churn.

Output: `data/processed/backtest_snapshots.csv`.
'''
    path.write_text(body, encoding="utf-8")


def run_backtesting(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    report_path: Path = DEFAULT_REPORT,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Read cleaned purchases, create snapshots, and write output and audit."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Cleaned transaction file not found: {input_path}")
    transactions = pd.read_csv(input_path, parse_dates=["invoice_date"])
    snapshots, audits = build_backtest_snapshots(transactions)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshots.to_csv(output_path, index=False, date_format="%Y-%m-%d %H:%M:%S")
    write_leakage_audit(audits, report_path)
    for audit in audits:
        print(
            f"{audit['cutoff'].date()} ({audit['snapshot_role']}): "
            f"{audit['eligible_customers']:,} eligible, churn {audit['churn_count']:,} "
            f"({audit['churn_pct']:.2f}%), non-churn {audit['non_churn_count']:,} "
            f"({audit['non_churn_pct']:.2f}%)."
        )
    print(f"Saved temporal snapshots: {output_path}")
    print(f"Saved leakage audit: {report_path}")
    return snapshots, audits


if __name__ == "__main__":
    run_backtesting()
