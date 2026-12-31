# ANTBOX Customer Retention Intelligence

ANTBOX is a reproducible customer churn analysis project built with the UCI Online Retail II transaction dataset. It develops temporally evaluated churn predictions and a customer retention decision dashboard. Churn probabilities and historical outcome labels are kept separate in prospective targeting and retrospective evaluation.

## Objectives

- Clean the source retail transactions and describe customer purchase histories.
- Build leakage-aware temporal snapshots and evaluate three churn approaches.
- Compare heuristic, churn-only, and expected-value retention policies under configurable campaign assumptions.
- Explore the results in a Streamlit dashboard without fitting models when campaign controls change.

## Technology

Python 3.14, pandas, scikit-learn, joblib, matplotlib, pytest, and Streamlit. Exact package versions are pinned in `requirements.txt`.

## Project architecture

```text
app/                 Streamlit UI, validated file loading, presentation components
data/raw/            Original UCI workbook (kept unchanged and excluded from Git)
data/processed/      Clean transactions, customer features, temporal snapshots
docs/                Data, modelling, targeting, and application methodology
models/              Saved fitted Logistic Regression and Gradient Boosting pipelines
outputs/             Metrics, predictions, policy results, and generated figures
reports/             Data quality, leakage, model, and policy reports
src/                 Download, cleaning, backtesting, models, evaluation, targeting, pipeline
tests/               Deterministic unit tests for project rules and calculations
```

## Data source

The source is the [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii), downloaded by `src/data_download.py` to `data/raw/online_retail_II.xlsx`. The source workbook is preserved unchanged. `reports/data_quality_report.md` records dataset inspection and the cleaning policy.

## Installation and execution

Use Python 3.14 and run these commands from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If the raw workbook is not present, download it first:

```powershell
python src/data_download.py
```

Run the complete Part A-D pipeline:

```powershell
python src/run_pipeline.py
```

Run the test suite:

```powershell
python -m pytest -q tests
```

Launch the dashboard:

```powershell
streamlit run app/app.py
```

## Dashboard features

The six dashboard sections provide an overview, model comparison, customer lookup, campaign configuration, policy comparison, and profitability analysis. The sidebar controls are shared across sections and accept either a percentage of eligible customers or a fixed quarterly monetary budget, plus retention cost, save rate, and gross margin. Changes recalculate the customer cap, all policy rankings and selections, retrospective outcomes, bootstrap intervals, and heatmap values. Saved Part C predictions are reused; campaign controls do not retrain models.

Customer lookup shows the saved Logistic Regression churn probability and predicted class, snapshot purchase features, last-90-day spend, expected value, and ranks and selection status under each policy. Unknown IDs are reported without inventing values. Historical outcome labels are labelled separately and are not used in prospective ranking.

## Model comparison methodology

The dashboard displays the recency baseline, Logistic Regression, and Gradient Boosting from `outputs/model_metrics.csv`. June 2010 and December 2010 are in-sample training diagnostics. June 2011 is the primary out-of-time test. It includes precision, recall, F1, Average Precision (PR-AUC), ROC-AUC, and Brier score where a probability is available. Best-on-metric markers are calculated separately within each snapshot; the project does not select a model from training performance alone. Saved predictions in `outputs/model_predictions.csv` supply Part D and the dashboard.

## Targeting policy methodology

All policies use the same eligible June 2011 population and cap. The heuristic ranks by days since last purchase; churn-only ranks by saved Logistic Regression probability; expected-value ranks by predicted probability × assumed save rate × gross margin × last-90-day spend − retention cost and selects only positive values. Last-90-day spend is the sum of cleaned line revenue in `[2011-03-03, 2011-06-01)`. Actual labels are joined after prospective selection for retrospective estimates.

Percentage mode uses `floor(eligible customers × percentage / 100)`. Fixed-budget mode uses `floor(quarterly budget / retention cost per customer)`. The same settings are applied to all three policies. Policy selection on the dashboard is determined from the calculated retrospective estimated net profit under the active assumptions.

## Bootstrap and break-even analysis

The dashboard recomputes 1,000 customer-level bootstrap replicates with seed 42 for each active configuration. Each sampled customer keeps their prospective features and observed outcome together, then policies rerank and reselect. The break-even heatmap varies save rate and gross margin while holding active policy selections fixed; its zero contour marks estimated break-even. Both are historical sensitivity estimates, not guaranteed future results.

## Limitations

The churn label describes a 90-day purchase window, and model metrics are specific to the configured temporal snapshots. Retention policy calculations use assumed save rate, margin, and contact cost; retrospective associations do not demonstrate campaign causality or realised profit. Last-90-day spend is a historical proxy, not a revenue forecast. The dashboard is local decision support, not a deployed service.

## Reproducibility

The pipeline, saved outputs, pinned dependencies, deterministic model settings, and fixed bootstrap seed make the project rerunnable. Keep `data/raw/online_retail_II.xlsx` unchanged. Re-run `python src/run_pipeline.py` after replacing source data or intentionally changing upstream methodology, then launch the dashboard against the generated project outputs.
