# Targeting Policy Comparison

Generated from the June 2011 final out-of-time snapshot. Prospective rankings and selections were created before final labels were joined for retrospective evaluation. These profits are estimates, not realised business results.

## Campaign configuration

- Budget mode: `percentage`
- Customer target percentage: 10.0%
- Quarterly monetary budget: not active
- Retention cost per selected customer: $15.00
- Assumed save rate: 25%
- Gross margin: 30%
- The percentage-mode customer cap is `floor(eligible customers * percentage / 100)`; the fixed-budget cap is `floor(budget / cost per customer)`. All policies use the same cap and eligible population.

## Expected spend and value

Last-90-day spend is calculated per customer from `cleaned_transactions.csv` using purchase dates in `[2011-03-03, 2011-06-01)`. It is not the Part B 180-day monetary feature. Only pre-cutoff transaction lines contribute. The selected churn probability source is the saved Part C Logistic Regression prediction; actual churn labels are not included in prospective population construction or ranking.

`Expected Net Value = predicted P(churn) * save rate * gross margin * last-90-day spend - retention cost`. This is a prospective expected-value estimate under campaign assumptions. Actual observed churn is only merged after selection.

## Policy definitions

- **Heuristic:** descending recency, then ascending CustomerID; no predicted probability affects rank.
- **Churn-only:** descending saved Logistic Regression churn probability, then ascending CustomerID; spend and expected value do not affect rank.
- **Expected-value:** descending expected net value, then ascending CustomerID; only values strictly greater than zero are eligible for selection, within the shared customer cap.

## Retrospective June 2011 evaluation

Observed churn customers in the following 90-day label window are counted as potentially saveable. Non-churn customers contribute no retained spend. Estimated retained customers are selected observed churn count times save rate; retained revenue is save rate times selected churn-customer last-90-day spend; gross margin is retained revenue times margin; estimated net profit subtracts the cost of every selected contact.

| Policy | Eligible | Selected | Selected observed churn | Selected observed non-churn | Campaign expenditure | Estimated retained customers | Estimated retained revenue | Estimated gross margin | Estimated net profit | Budget utilisation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| heuristic | 2,659 | 265 | 187 | 78 | $3,975.00 | 46.75 | $0.00 | $0.00 | $-3,975.00 | 100.00% |
| churn_only | 2,659 | 265 | 192 | 73 | $3,975.00 | 48.00 | $0.00 | $0.00 | $-3,975.00 | 100.00% |
| expected_value | 2,659 | 265 | 99 | 166 | $3,975.00 | 24.75 | $39,866.25 | $11,959.88 | $7,984.88 | 100.00% |

For percentage mode, budget utilisation is the share of the common customer allocation used. For fixed mode, it is campaign expenditure divided by the monetary budget. Expected-value can use less than its cap when fewer customers have positive expected value.

## Customer-level bootstrap intervals

The 95% intervals use 1,000 bootstrap replicates with seed 42. Each replicate samples eligible customers with replacement, keeps each sampled customer's prospective features and eventual observed label together, reapplies ranking and selection under the same budget, then recalculates estimated net profit. Resampling occurs at customer level, not transaction-line level. These intervals describe sampling variability under this historical population and fixed assumptions; they are not guarantees of future or realised profit.

| Policy | Point estimate | Lower 95% | Upper 95% | Iterations |
|---|---:|---:|---:|---:|
| heuristic | $-3,975.00 | $-3,975.00 | $-3,975.00 | 1,000 |
| churn_only | $-3,975.00 | $-3,975.00 | $-3,975.00 | 1,000 |
| expected_value | $7,984.88 | $4,666.43 | $12,439.36 | 1,000 |

## Break-even sensitivity

`outputs/figures/break_even_heatmap.png` uses fixed actual policy selections and observed final-test churn outcomes, varying save rate from 0% to 50% in 5-point steps and gross margin from 0% to 60% in 5-point steps. Retention cost remains $15.00 per selected customer. The black contour is zero estimated net profit; green regions are positive and red regions negative. Changing save rate or margin in this sensitivity view does not re-rank or reselect customers.

| Policy | Selected observed-churn spend | Grid minimum profit | Grid maximum profit | Profitable grid cells | Break-even boundary |
|---|---:|---:|---:|---:|---|
| heuristic | $0.00 | $-3,975.00 | $-3,975.00 | 0/143 | no finite boundary (selected observed-churn spend is zero) |
| churn_only | $0.00 | $-3,975.00 | $-3,975.00 | 0/143 | no finite boundary (selected observed-churn spend is zero) |
| expected_value | $159,465.01 | $-3,975.00 | $43,864.50 | 97/143 | save rate * margin >= 0.024927 |

## Business-owner recommendation

The Expected-value policy is preferred because it produced the highest estimated net profit in the June 2011 retrospective comparison. It yielded estimated net profit of $7,985 with campaign expenditure of $3,975, compared with Churn-only at $-3,975 and Heuristic at $-3,975. The largest risk is the assumed save rate, because retrospective estimates do not establish realised intervention lift or profit.

The largest methodological risks are the assumed save rate and gross margin, the last-90-day spend proxy, and the retrospective nature of applying an assumed intervention to historical churn labels. Predicted churn probability is not observed churn, and historical outcome labels do not establish causal campaign lift.

Outputs: `outputs/targeting_policy_results.csv`, `outputs/customer_targeting_recommendations.csv`, `outputs/bootstrap_profit_intervals.csv`, `outputs/figures/bootstrap_profit_comparison.png`, and `outputs/figures/break_even_heatmap.png`.
