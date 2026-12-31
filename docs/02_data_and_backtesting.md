# Data preparation and temporal backtesting

Part A reads the UCI workbook without modifying it, combines both sheets, and retains positive-quantity, positive-price purchase rows with a usable CustomerID and invoice date. Exact duplicate, cancellation, return, invalid-value, and missing-ID exclusions are recorded in `reports/data_quality_report.md`. The customer summary in `customer_features.csv` is descriptive across all available history and must not be used for temporal modelling.

## Temporal snapshots

`src/backtesting.py` builds one customer row per cutoff from `cleaned_transactions.csv`. It never reads the all-history customer summary. A customer is eligible only when at least one cleaned purchase occurs in the 180-day feature window.

| Cutoff | Role | Feature interval | Label interval |
|---|---|---|---|
| 2010-06-01 | training | [2009-12-03, 2010-06-01) | [2010-06-01, 2010-08-30) |
| 2010-12-01 | training | [2010-06-04, 2010-12-01) | [2010-12-01, 2011-03-01) |
| 2011-06-01 | final_test | [2010-12-03, 2011-06-01) | [2011-06-01, 2011-08-30) |

All intervals are half-open. A transaction exactly at the cutoff is outcome-only, and one exactly at the outcome end is excluded from that label.

For each cutoff, features are independently calculated as follows:

- `recency_days`: days from last feature-window purchase to cutoff.
- `frequency_invoice_count`: distinct invoices in the feature window.
- `monetary_spend`: sum of purchase line revenue in the feature window.
- `total_quantity`: sum of purchased quantity in the feature window.
- `average_order_value`: monetary spend divided by distinct invoice count.

`recency_days` uses Pandas `.dt.days`; values are whole elapsed days, with any sub-day remainder discarded. The pipeline checks the requested window boundaries against the minimum and maximum observed cleaned transaction timestamps. This confirms that the requested intervals lie within the overall observed date range, but does not establish complete transaction coverage for every individual date.

CustomerID is an identifier, not a predictive feature. `churn_90d` is 1 when no cleaned purchase occurs in the following 90 days and 0 when at least one occurs. It is a behavioural inactivity proxy, not confirmed permanent churn.

The two training outcome windows end before the final test cutoff, and the three outcome windows are non-overlapping. No customer-level random split is used. The final test snapshot and its labels are held for later evaluation and must not be used in training, feature selection, or tuning.

Run the full Part A and Part B pipeline from the repository root with:

```powershell
python src/run_pipeline.py
```

The temporal dataset is written to `data/processed/backtest_snapshots.csv`; actual class counts, coverage, and executed leakage checks are recorded in `reports/leakage_audit.md`.
