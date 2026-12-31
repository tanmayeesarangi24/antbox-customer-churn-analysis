# Temporal Backtesting and Leakage Audit

Generated from the cleaned transactions by `src/backtesting.py`. Every result below was calculated during the pipeline run.

## Snapshot windows and class balance

Boundaries are half-open: features use `[cutoff - 180 days, cutoff)` and labels use `[cutoff, cutoff + 90 days)`. Thus a transaction exactly at a cutoff is outcome-only; a transaction exactly at the outcome end is outside that label window. Eligible customers have at least one cleaned purchase in the feature window.

| Cutoff | Role | Feature range | Outcome range | Eligible | Churn (count, %) | Non-churn (count, %) |
|---|---|---|---|---:|---:|---:|
| 2010-06-01 | training | [2009-12-03, 2010-06-01) | [2010-06-01, 2010-08-30) | 2,669 | 1,337 (50.09%) | 1,332 (49.91%) |
| 2010-12-01 | training | [2010-06-04, 2010-12-01) | [2010-12-01, 2011-03-01) | 3,479 | 2,159 (62.06%) | 1,320 (37.94%) |
| 2011-06-01 | final_test | [2010-12-03, 2011-06-01) | [2011-06-01, 2011-08-30) | 2,659 | 1,328 (49.94%) | 1,331 (50.06%) |

Coverage and boundary issues: each requested interval's start and end were checked against the minimum and maximum cleaned transaction timestamps. This confirms that the intervals fall within the observed overall date range; it does not prove that every individual date has complete transaction coverage. An interval outside the observed range stops output generation; no cutoff was silently moved.

## Feature construction

Each cutoff is aggregated independently from cleaned purchase rows in its own feature window. Predictive feature columns are `recency_days`, `frequency_invoice_count`, `monetary_spend`, `total_quantity`, `average_order_value`. CustomerID is retained only as an identifier. Average order value is feature-window purchase spend divided by distinct feature-window invoice count. `recency_days` uses Pandas `.dt.days`, so it is measured in whole elapsed days and discards any sub-day remainder.

Part A removes cancellation rows (C-prefixed invoice identifiers) and negative-quantity return rows. These are filtered as individual dated records; a cancellation or return dated after a cutoff cannot remove an earlier purchase from that cutoff's feature window. No all-history customer summary is used.

## Executed leakage checks

- 2010-06-01 feature rows end before cutoff: **True** (max feature timestamp: `2010-05-30 15:58:00`; cutoff: `2010-06-01 00:00:00`)
- 2010-06-01 feature/outcome rows are disjoint: **True** (first outcome timestamp: `2010-06-01 09:02:00`)
- 2010-06-01 full window supported by observed coverage: **True** (source coverage `2009-12-01 07:45:00` to `2011-12-09 12:50:00`)
- 2010-12-01 feature rows end before cutoff: **True** (max feature timestamp: `2010-11-30 19:35:00`; cutoff: `2010-12-01 00:00:00`)
- 2010-12-01 feature/outcome rows are disjoint: **True** (first outcome timestamp: `2010-12-01 08:26:00`)
- 2010-12-01 full window supported by observed coverage: **True** (source coverage `2009-12-01 07:45:00` to `2011-12-09 12:50:00`)
- 2011-06-01 feature rows end before cutoff: **True** (max feature timestamp: `2011-05-31 15:41:00`; cutoff: `2011-06-01 00:00:00`)
- 2011-06-01 feature/outcome rows are disjoint: **True** (first outcome timestamp: `2011-06-01 07:37:00`)
- 2011-06-01 full window supported by observed coverage: **True** (source coverage `2009-12-01 07:45:00` to `2011-12-09 12:50:00`)
- Training outcome windows end by the final test cutoff: **True**.
- All three outcome windows are pairwise non-overlapping: **True**.
- CustomerID is excluded from predictive feature columns: **True**.

The final snapshot is designated `final_test`. Its labels are retained for later final evaluation, but this stage performs no fitting, feature selection, threshold selection, or tuning. The two earlier snapshots are historical training data; final-test labels must not be used during those later decisions.

The churn label is a **90-day behavioural inactivity proxy**: `1` means no cleaned purchase in the following outcome window; `0` means at least one. It does not assert permanent customer churn.

Output: `data/processed/backtest_snapshots.csv`.
