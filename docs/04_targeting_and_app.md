# Customer targeting and policy evaluation

Part D evaluates three customer-selection policies on the June 2011 final out-of-time snapshot. It uses the Part C Logistic Regression predicted churn probability for the churn-only rank and expected-value calculation. Actual June 2011 outcome labels are deliberately excluded from prospective population construction, scoring, sorting, and selection; they are joined after selections are fixed for retrospective evaluation.

## Last-90-day spend and expected net value

For cutoff 2011-06-01, expected spend is the sum of cleaned purchase line revenue in `[2011-03-03, 2011-06-01)`. This is calculated from `cleaned_transactions.csv` and excludes cutoff-day and future transactions. It is a historical spend proxy, not a forecast of future revenue.

`Expected Net Value = predicted P(churn) * save rate * gross margin * last-90-day spend - retention cost`

The default assumptions are $15 retention cost per selected customer, 25% save rate, and 30% gross margin. `CampaignConfig` validates and accepts different campaign settings without retraining or reloading model fit logic. `ANTBOX_BUDGET_MODE=percentage` with `ANTBOX_CUSTOMER_TARGET_PERCENTAGE` configures percentage mode. Fixed mode uses `ANTBOX_BUDGET_MODE=fixed` and `ANTBOX_QUARTERLY_CAMPAIGN_BUDGET`. The Streamlit interface in Part E should pass widget values directly into the same configuration object.

## Policies and budgets

- **Heuristic:** descending days since last purchase, with ascending CustomerID as the tie-break.
- **Churn-only:** descending saved Logistic Regression predicted churn probability. Expected spend and value do not affect this rank.
- **Expected-value:** descending expected net value, with ascending CustomerID as the tie-break. Only strictly positive values can be selected.

Percentage mode caps each policy at `floor(eligible customers * percentage / 100)`. Fixed-budget mode caps it at `floor(quarterly budget / retention cost)`. All policies receive the same eligible population and cap. The expected-value policy can select fewer customers if not enough have positive expected net value.

## Retrospective evaluation and uncertainty

After prospective selections are complete, observed churn customers are treated as potentially saveable at the assumed save rate; observed non-churn customers contribute no retained spend. Estimated retained revenue is save rate times the selected churn customers' last-90-day spend; estimated gross margin applies the margin assumption; estimated net profit subtracts the retention cost for every selected customer. These values are retrospective estimates, not realised business profit or causal lift.

Customer-level bootstrap intervals resample eligible customers with replacement, preserving each sampled customer's prospective fields and observed outcome together. Each replicate reranks and reselects under the active budget and positive expected-value rule. The generated 95% intervals describe sampling variation under this fixed historical sample and assumptions, not guaranteed future performance.

The break-even heatmap holds the actual policy selections fixed and varies save rate (0–50%) and gross margin (0–60%); its zero contour separates estimated positive and negative net-profit regions. It does not reselect customers at each heatmap coordinate.

Current calculated outcomes, the three-sentence recommendation, bootstrap intervals, and figures are in `reports/targeting_policy_comparison.md` and `outputs/`.

## Part E Streamlit application

Launch the completed local app from the repository root with `streamlit run app/app.py`. `app/data_loader.py` validates and loads the generated Part B/C CSV outputs; `app/calculations.py` calls the Part D functions; and `app/components.py` renders reusable profit interval and heatmap charts. The six navigation sections are Dashboard, Model Comparison, Customer Lookup, Campaign Configuration, Policy Comparison, and Profitability Analysis.

The sidebar accepts percentage or fixed monetary budgets and editable retention cost, save rate, and gross margin. Changes create an active `CampaignConfig`, then recalculate the common customer cap, prospective population, all policy ranks and selections, retrospective estimates, customer bootstrap intervals, and break-even grids. Saved Part C predictions are reused; campaign setting changes do not train models. Streamlit caches loaded project data and calculations for active settings.

Customer lookup uses saved Logistic Regression probabilities and predictions alongside June 2011 snapshot features and active policy recommendations. Last-90-day spend remains the pre-cutoff interval `[2011-03-03, 2011-06-01)`. Observed churn is labelled as retrospective information and is not used to construct prospective recommendations. The dashboard's policy recommendation is selected from calculated retrospective estimated net profits for active settings; these estimates are not realised or causal business outcomes.

Run the full suite with `python -m pytest -q tests`. Streamlit is pinned in `requirements.txt`.

Run Parts A–D from the repository root with:

```powershell
python src/run_pipeline.py
```
