"""ANTBOX Customer Retention Intelligence Streamlit application."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:  # package context for tests; local modules when Streamlit executes this file
    from .calculations import calculate_campaign_view
    from .components import POLICY_LABELS, money, render_business_callout, render_heatmap, render_profit_intervals
    from .data_loader import load_project_data, lookup_customer
except ImportError:  # pragma: no cover - Streamlit script entry point
    from calculations import calculate_campaign_view
    from components import POLICY_LABELS, money, render_business_callout, render_heatmap, render_profit_intervals
    from data_loader import load_project_data, lookup_customer
from src.targeting import CampaignConfig


st.set_page_config(
    page_title="ANTBOX | Customer Retention Intelligence",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp, [data-testid="stAppViewContainer"] { background: #F7F9FC; color: #14294B; }
      [data-testid="stSidebar"] { background: #14294B; }
      [data-testid="stSidebar"] * { color: #F8FAFC !important; }
      .antbox-brand { font-size: 14px; font-weight: 600; letter-spacing: .12em; color: #0F766E; }
      h1 { color: #14294B !important; font-size: 34px !important; font-weight: 600 !important; }\n      h2, h3 { color: #14294B !important; font-size: 24px !important; font-weight: 600 !important; }\n      p, label, [data-testid="stCaptionContainer"] { color: #475569; font-size: 16px; }
      [data-testid="stMetric"] { box-sizing: border-box; background: #FFFFFF; border: 1px solid #E2E8F0; padding: 20px; border-radius: 12px; min-height: 132px; height: 100%; box-shadow: none; }
      [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { color: #475569 !important; opacity: 1 !important; font-size: 14px !important; font-weight: 400 !important; }
      [data-testid="stMetricValue"], [data-testid="stMetricValue"] * { color: #14294B !important; opacity: 1 !important; font-weight: 600 !important; font-variant-numeric: tabular-nums; white-space: normal !important; overflow-wrap: anywhere; }
      .st-key-hero_row [data-testid="stMetricValue"] { font-size: 40px !important; }
      .st-key-secondary_row [data-testid="stMetricValue"] { font-size: 28px !important; }
      [data-testid="stMetricDelta"] { display: none; }
      .business-callout { background: #ECF5F3; border: 2px solid #0F766E; border-radius: 12px; padding: 20px; margin: 16px 0 24px; color: #14294B; }
      .callout-label { color: #475569; font-size: 14px; margin-bottom: 4px; }
      .callout-heading { color: #0F766E; font-size: 24px; line-height: 1.3; font-weight: 600; margin-bottom: 10px; }
      .business-callout ul { margin: 0; padding-left: 22px; color: #14294B; font-size: 16px; line-height: 1.5; }
      .business-callout li { margin: 4px 0; }
      .recommendation-figures { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; margin-top: 18px; }
      .recommendation-figures div { display: flex; flex-direction: column; gap: 4px; }
      .recommendation-figures span { color: #475569; font-size: 14px; }
      .recommendation-figures strong { color: #14294B; font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums; }
      .assumption-list { border: 1px solid #E2E8F0; border-radius: 12px; padding: 12px 16px; background: #FFFFFF; min-height: 132px; }
      .assumption-row { display: flex; justify-content: space-between; gap: 12px; padding: 9px 0; border-bottom: 1px solid #E2E8F0; }
      .assumption-row:last-child { border-bottom: 0; }
      .assumption-row span { color: #475569; font-size: 14px; }
      .assumption-row strong { color: #14294B; font-size: 16px; font-weight: 600; }
      @media (max-width: 560px) { .recommendation-figures { grid-template-columns: 1fr; gap: 10px; } }
      .policy-eyebrow { color: #475569; font-size: 14px; font-weight: 400; margin-bottom: 6px; }
      .policy-name { color: #0F766E; font-size: 24px; line-height: 1.3; font-weight: 600; margin-bottom: 8px; }
      .policy-count { color: #14294B; font-size: 18px; line-height: 1.45; margin-bottom: 6px; }
      .policy-count strong { font-weight: 600; }
      .policy-detail { color: #475569; font-size: 14px; line-height: 1.45; }
      .section-gap { margin-top: 32px; }
      @media (max-width: 900px) {
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 16px !important; }
        [data-testid="stHorizontalBlock"] > [data-testid="column"] { flex: 1 1 45% !important; min-width: 260px !important; }
      }
      @media (max-width: 560px) {
        [data-testid="stHorizontalBlock"] > [data-testid="column"] { flex: 1 1 100% !important; min-width: 100% !important; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading validated project outputs…")
def cached_project_data() -> dict[str, pd.DataFrame]:
    return load_project_data(PROJECT_ROOT)


@st.cache_data(show_spinner="Recalculating campaign targeting and retrospective estimates…")
def cached_campaign(
    snapshots: pd.DataFrame,
    transactions: pd.DataFrame,
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    mode: str,
    percentage: float,
    budget: float,
    cost: float,
    save_rate: float,
    margin: float,
) -> dict:
    data = {
        "snapshots": snapshots,
        "transactions": transactions,
        "model_predictions": predictions,
        "model_metrics": metrics,
    }
    config = CampaignConfig(
        budget_mode=mode,
        targeting_percentage=percentage if mode == "percentage" else None,
        quarterly_campaign_budget=budget if mode == "fixed" else None,
        retention_cost_per_customer=cost,
        save_rate=save_rate,
        gross_margin=margin,
    )
    return calculate_campaign_view(data, config, bootstrap_iterations=1000)


st.sidebar.markdown('<div class="antbox-brand">ANTBOX</div>', unsafe_allow_html=True)
st.sidebar.caption("Customer Retention Intelligence")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Model Comparison", "Customer Lookup", "Campaign Configuration", "Policy Comparison", "Profitability Analysis"],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.subheader("Campaign controls")
budget_mode = st.sidebar.radio("Budget mode", ["Percentage of eligible customers", "Fixed quarterly budget"], key="budget_mode_label")
mode = "percentage" if budget_mode.startswith("Percentage") else "fixed"
if mode == "percentage":
    percentage = st.sidebar.slider("Customers to target", 0, 100, 10, 1, format="%d%%", help="The common policy cap is floor(eligible customers × percentage).")
    budget = 0.0
else:
    percentage = 10.0
    budget = st.sidebar.number_input("Quarterly campaign budget ($)", min_value=0.0, value=3975.0, step=250.0, format="%.2f")
cost = st.sidebar.number_input("Retention cost per customer ($)", min_value=0.01, value=15.0, step=1.0, format="%.2f")
save_rate_pct = st.sidebar.slider("Assumed save rate", 0, 100, 25, 1, format="%d%%")
margin_pct = st.sidebar.slider("Gross margin", 0, 100, 30, 1, format="%d%%")
st.sidebar.caption("Changing these controls recalculates targeting and historical profitability estimates.")

st.markdown('<div class="antbox-brand">ANTBOX</div>', unsafe_allow_html=True)
st.title("Customer Retention Intelligence")
st.caption("June 2011 out-of-time customer snapshot. Campaign outcomes are historical estimates.")

try:
    data = cached_project_data()
    view = cached_campaign(
        data["snapshots"], data["transactions"], data["model_predictions"], data["model_metrics"],
        mode, float(percentage), float(budget), float(cost), save_rate_pct / 100, margin_pct / 100,
    )
except (FileNotFoundError, ValueError, OSError) as exc:
    st.error(f"Dashboard data could not be loaded or calculated: {exc}")
    st.info("Customer and campaign results are temporarily unavailable. Please try again after the data refresh completes.")
    st.stop()

results = view["results"]
winner_row = results.sort_values(["estimated_net_profit", "policy"], ascending=[False, True], kind="stable").iloc[0]
winner = str(winner_row["policy"])
selected_count = int(winner_row["selected_customers"])
current_spend = float(winner_row["campaign_expenditure"])
current_budget = (
    float(budget) if mode == "fixed"
    else int(winner_row["maximum_customer_count"]) * cost
)
policy_table = results.copy()
policy_table["policy"] = policy_table["policy"].map(POLICY_LABELS)


def metric_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Add a per-snapshot best marker without treating in-sample as test evidence."""
    shown = frame.copy()
    labels = []
    for _, group in shown.groupby("snapshot_date", sort=False):
        winners = {
            "precision": group["precision"].idxmax(),
            "recall": group["recall"].idxmax(),
            "f1": group["f1"].idxmax(),
            "average_precision": group["average_precision"].idxmax(),
            "roc_auc": group["roc_auc"].idxmax(),
        }
        valid_brier = group["brier_score"].dropna()
        if not valid_brier.empty:
            winners["brier_score"] = valid_brier.idxmin()
        for index in group.index:
            earned = [name for name, best_index in winners.items() if index == best_index]
            labels.append((index, ", ".join(earned)))
    shown["best_on"] = ""
    for index, value in labels:
        shown.loc[index, "best_on"] = value
    return shown


if page == "Dashboard":
    st.subheader("Dashboard overview")
    st.caption("All estimates are based on June 2011 historical data.")
    predicted = data["model_predictions"].loc[
        data["model_predictions"]["snapshot_role"].eq("final_test")
        & data["model_predictions"]["model_name"].eq("logistic_regression")
    ]
    final_labels = data["snapshots"].loc[
        data["snapshots"]["snapshot_role"].eq("final_test"), "churn_90d"
    ].astype(int)
    predicted_count = int(predicted["predicted_churn"].sum())
    predicted_rate = float(predicted["predicted_churn"].mean())
    profit = float(winner_row["estimated_net_profit"])
    expenditure = float(winner_row["campaign_expenditure"])
    return_on_spend = profit / expenditure * 100 if expenditure > 0 else 0.0
    eligible_count = len(view["population"])
    selected_share = selected_count / eligible_count * 100 if eligible_count else 0.0
    best_profit = float(winner_row["estimated_net_profit"])
    ordered_profit = results.sort_values("estimated_net_profit", ascending=False, kind="stable")
    next_best_profit = float(ordered_profit.iloc[1]["estimated_net_profit"])
    gain_over_next = best_profit - next_best_profit
    if best_profit > 0:
        render_business_callout(
            f"Use {POLICY_LABELS[winner]} targeting",
            f"Contact {selected_count:,} selected customers for {money(expenditure, decimals=0)}.",
            f"Estimated net profit {money(best_profit, decimals=0)} and return on spend {return_on_spend:,.0f}%.",
            f"It leads the next-best policy by {money(gain_over_next, decimals=0)} in estimated net profit.",
            figures=[("Estimated net profit", money(best_profit, decimals=0)), ("Return on spend", f"{return_on_spend:,.0f}%"), ("Gain over next best policy", money(gain_over_next, decimals=0))],
        )
    else:
        render_business_callout(
            "No policy is profitable under these settings",
            f"No campaign is recommended for the current selection of {selected_count:,} customers.",
            f"The best estimated outcome is {money(best_profit, decimals=0)} after {money(expenditure, decimals=0)} in campaign spend.",
            "All three targeting policies have non-positive estimated net profit under the current assumptions.",
        )
    with st.container(key="hero_row"):
        hero = st.columns(3, gap="medium")
        hero[0].metric(
            "Estimated net profit", money(profit, decimals=0),
            help=(f"Historical estimate using {mode} budget mode; target cap of "
                  f"{int(winner_row['maximum_customer_count']):,} customers; contact cost "
                  f"{money(cost, decimals=0)} per customer; assumed save rate {save_rate_pct}%; "
                  f"and gross margin {margin_pct}%. Not causal uplift or guaranteed profit."),
        )
        hero[1].metric(
            "Estimated return on spend", f"{return_on_spend:,.0f}%",
            help="Estimated net profit divided by campaign expenditure, expressed as a percentage. Not a causal return measurement.",
        )
        hero[2].metric(
            "Selected customers", f"{selected_count:,}",
            help=f"{selected_share:.1f}% of {eligible_count:,} eligible customers.",
        )
    secondary = st.columns(4, gap="medium")
    with st.container(key="secondary_row"):
        secondary[0].metric("Eligible customers", f"{eligible_count:,}")
        secondary[1].metric(
            "Predicted churn", f"{predicted_count:,} ({predicted_rate:.1%})",
            help="Number and share classified as churners by Logistic Regression. The current model classification threshold is 0.50 probability. Predicted churn is not observed churn.",
        )
        secondary[2].metric(
            "Observed churn prevalence", f"{final_labels.mean():.1%}",
            help="Observed June 2011 final-test labels, shown only as a retrospective population statistic.",
        )
        secondary[3].metric(
            "Campaign expenditure", money(expenditure, decimals=0),
            help=f"Estimated campaign expenditure. Current budget cap: {money(current_budget, decimals=0)}.",
        )
        secondary[3].caption(f"of {money(current_budget, decimals=0)} budget")
    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    left, right = st.columns(2, gap="medium")
    with left:
        st.subheader("Model performance: final out-of-time test")
        final = data["model_metrics"].loc[data["model_metrics"]["snapshot_role"].eq("final_test")]
        st.bar_chart(final.set_index("model_name")[["f1", "average_precision", "roc_auc"]])
    with right:
        st.subheader("Policy estimated net profit")
        st.bar_chart(policy_table.set_index("policy")[["estimated_net_profit"]])
    st.caption("Model classifications and observed churn labels are separate quantities. Policy outcomes use observed labels only for retrospective evaluation.")

elif page == "Model Comparison":
    st.subheader("Model comparison")
    st.markdown("June 2010 and December 2010 are **in-sample training diagnostics**. June 2011 is the **primary out-of-time test**; do not choose a model from training performance alone.")
    metrics = data["model_metrics"].copy()
    order = {"recency_baseline": "Recency baseline", "logistic_regression": "Logistic Regression", "gradient_boosting": "Gradient Boosting"}
    metrics["approach"] = metrics["model_name"].map(order)
    metrics["snapshot"] = pd.to_datetime(metrics["snapshot_date"]).dt.strftime("%B %Y")
    metrics["partition"] = metrics["evaluation_partition"]
    table = metric_table(metrics)
    st.dataframe(
        table[["snapshot", "partition", "approach", "customer_count", "churn_prevalence", "precision", "recall", "f1", "average_precision", "roc_auc", "brier_score", "best_on"]]
        .rename(columns={"customer_count": "Customers", "churn_prevalence": "Observed prevalence", "precision": "Precision", "recall": "Recall", "f1": "F1", "average_precision": "Average Precision (PR-AUC)", "roc_auc": "ROC-AUC", "brier_score": "Brier score", "best_on": "Best on (this snapshot)"})
        .style.format({"Observed prevalence": "{:.1%}", "Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}", "Average Precision (PR-AUC)": "{:.3f}", "ROC-AUC": "{:.3f}", "Brier score": "{:.3f}"}, na_rep="N/A"),
        width="stretch", hide_index=True,
    )
    st.subheader("Metric comparison across snapshots")
    metric_choice = st.selectbox("Metric", ["f1", "precision", "recall", "average_precision", "roc_auc", "brier_score"], format_func=lambda x: {"average_precision": "Average Precision (PR-AUC)", "brier_score": "Brier score"}.get(x, x.replace("_", " ").title()))
    chart = metrics.pivot(index="snapshot", columns="approach", values=metric_choice)
    if metric_choice == "brier_score":
        st.caption("Lower is better. The non-probabilistic recency baseline has no Brier score.")
    else:
        st.caption("Higher is better. Best-on markers in the table are calculated independently for each snapshot and metric.")
    st.line_chart(chart)
    st.subheader("Reading the trade-offs")
    st.write("The recency baseline is transparent and requires no fitted model. Logistic Regression provides churn probabilities for expected-value targeting. Gradient Boosting can capture nonlinear patterns; compare all approaches on the June 2011 out-of-time test before making a deployment decision.")
    st.warning("The earlier snapshots are historical model-development results, not independent estimates of future performance.")

elif page == "Customer Lookup":
    st.subheader("Customer lookup")
    search = st.text_input("Customer ID", placeholder="Enter an ID, for example 12346", help="IDs are matched to the June 2011 final-test eligible population.")
    if search.strip():
        try:
            customer = lookup_customer(data, search, view["recommendations"])
        except (ValueError, KeyError) as exc:
            st.error(f"Customer details could not be assembled: {exc}")
        else:
            if customer is None:
                st.warning("That Customer ID is not in the June 2011 eligible customer population. Check the ID or refresh the customer data and predictions.")
            else:
                a, b, c, d = st.columns(4)
                a.metric("Predicted churn probability", f"{customer['predicted_probability']:.1%}")
                b.metric("Predicted class", "Churn" if customer["predicted_class"] else "No churn")
                c.metric("Days since last purchase", f"{customer['recency_days']:,}")
                d.metric("Expected net value", money(customer["expected_net_value"]))
                st.caption("Predicted probability and predicted class come from the Logistic Regression churn model. The historical observed label is not used to create recommendations.")
                st.subheader("Customer information")
                info = pd.DataFrame([
                    ("Customer ID", f"{customer['customer_id']:,}"), ("Purchase frequency", f"{customer['frequency']:,} invoices"),
                    ("Historical monetary spend at snapshot", money(customer["monetary_spend"])),
                    ("Last-90-day spend", money(customer["last_90_day_spend"])), ("Total cleaned-history quantity", f"{customer['total_quantity']:,.0f}"),
                    ("Average order value at snapshot", money(customer["average_order_value"])),
                ], columns=["Field", "Value"])
                st.dataframe(info, hide_index=True, width="stretch")
                st.subheader("Targeting information under active settings")
                policy_info = pd.DataFrame([
                    {"Policy": POLICY_LABELS[p], "Rank": customer["policies"][p]["rank"], "Selected": "Yes" if customer["policies"][p]["selected"] else "No", "Policy score": customer["policies"][p]["score"]}
                    for p in ("heuristic", "churn_only", "expected_value")
                ])
                st.dataframe(policy_info, hide_index=True, width="stretch")
                if customer["selected_policy"]:
                    render_business_callout(f"Selected under {POLICY_LABELS[customer['selected_policy']]}", "This customer is included in the current campaign selection.", f"Expected net value is {money(float(customer['expected_net_value']), decimals=0)}.", "The customer meets the selected policy ranking and current campaign cap.")
                else:
                    render_business_callout("Not selected under current campaign settings", "Do not include this customer in the current campaign.", f"Expected net value is {money(float(customer['expected_net_value']), decimals=0)}.", "The customer does not meet the current policy selection criteria or budget cap.")
                with st.expander("Historical label (retrospective only)"):
                    st.write("Observed June 2011 outcome label: **{}**. This outcome is shown for retrospective transparency and does not determine the prospective recommendation.".format("Churn" if customer["observed_churn"] else "No churn"))

elif page == "Campaign Configuration":
    st.subheader("Campaign configuration")
    st.markdown("Controls are in the sidebar and apply to all pages. They recalculate customer limits, rankings, selections, policy estimates, bootstrap intervals, and break-even grids using the existing churn predictions.")
    cfg_a, cfg_b, cfg_c = st.columns(3)
    cfg_a.metric("Budget mode", "Percentage" if mode == "percentage" else "Fixed monetary")
    cfg_b.metric("Maximum customer count", f"{int(winner_row['maximum_customer_count']):,}")
    cfg_c.markdown(
        '<div class="assumption-list"><div class="assumption-row"><span>Contact cost</span><strong>' + money(cost) +
        '</strong></div><div class="assumption-row"><span>Save rate</span><strong>' + f"{save_rate_pct}%" +
        '</strong></div><div class="assumption-row"><span>Gross margin</span><strong>' + f"{margin_pct}%" +
        '</strong></div></div>', unsafe_allow_html=True,
    )
    cfg_c.caption("Campaign assumptions")
    st.subheader("Current policy results")
    st.dataframe(policy_table[["policy", "eligible_customers", "selected_customers", "campaign_expenditure", "budget_utilization_pct", "estimated_net_profit"]].rename(columns={"policy": "Policy", "eligible_customers": "Eligible", "selected_customers": "Selected", "campaign_expenditure": "Campaign expenditure", "budget_utilization_pct": "Budget utilisation (%)", "estimated_net_profit": "Estimated net profit ($)"}).style.format({"Campaign expenditure": "${:,.2f}", "Budget utilisation (%)": "{:.1f}%", "Estimated net profit ($)": "${:,.2f}"}), width="stretch", hide_index=True)
    render_business_callout(f"Use {POLICY_LABELS[winner]} targeting" if float(winner_row["estimated_net_profit"]) > 0 else "No policy is profitable under these settings", f"Contact {int(winner_row['selected_customers']):,} customers for {money(float(winner_row['campaign_expenditure']), decimals=0)}." if float(winner_row["estimated_net_profit"]) > 0 else "Do not launch a campaign under the current assumptions.", f"Estimated net profit is {money(float(winner_row['estimated_net_profit']), decimals=0)}.", "This option has the highest estimated net profit among the three strategies." if float(winner_row["estimated_net_profit"]) > 0 else "All three strategies have non-positive estimated net profit.")

elif page == "Policy Comparison":
    st.subheader("Policy comparison")
    st.caption("All three policies receive the same eligible population and budget cap. Observed churn is joined only for retrospective evaluation after selections are fixed.")
    display = policy_table.rename(columns={
        "policy": "Policy", "eligible_customers": "Eligible customers", "selected_customers": "Selected customers",
        "campaign_expenditure": "Campaign expenditure ($)", "budget_utilization_pct": "Budget utilisation (%)",
        "observed_churn_customers": "Observed churn selected", "estimated_retained_customers": "Estimated retained customers",
        "estimated_retained_revenue": "Estimated retained revenue ($)", "estimated_gross_margin": "Estimated gross margin ($)",
        "estimated_net_profit": "Estimated net profit ($)",
    })
    columns = ["Policy", "Eligible customers", "Selected customers", "Campaign expenditure ($)", "Budget utilisation (%)", "Observed churn selected", "Estimated retained customers", "Estimated retained revenue ($)", "Estimated gross margin ($)", "Estimated net profit ($)"]
    display["Recommended"] = display["Policy"].eq(POLICY_LABELS[winner])
    st.dataframe(
        display[columns].style.apply(
            lambda row: ["background-color: #ECF5F3; font-weight: 600" if row["Policy"] == POLICY_LABELS[winner] else "" for _ in row],
            axis=1,
        ).format({
            "Eligible customers": "{:,.0f}", "Selected customers": "{:,.0f}",
            "Campaign expenditure ($)": "${:,.0f}", "Budget utilisation (%)": "{:.1f}%",
            "Estimated retained customers": "{:,.1f}", "Estimated retained revenue ($)": "${:,.0f}",
            "Estimated gross margin ($)": "${:,.0f}", "Estimated net profit ($)": "${:,.0f}",
        }),
        width="stretch", hide_index=True,
    )
    chart_col, count_col = st.columns(2)
    with chart_col:
        st.subheader("Estimated net profit")
        st.bar_chart(display.set_index("Policy")[["Estimated net profit ($)"]])
    with count_col:
        st.subheader("Campaign size and expenditure")
        st.bar_chart(display.set_index("Policy")[["Selected customers", "Campaign expenditure ($)"]])
    render_business_callout(f"Use {POLICY_LABELS[winner]} targeting" if float(winner_row["estimated_net_profit"]) > 0 else "No policy is profitable under these settings", f"Contact {int(winner_row['selected_customers']):,} customers for {money(float(winner_row['campaign_expenditure']), decimals=0)}." if float(winner_row["estimated_net_profit"]) > 0 else "Do not launch a campaign under the current assumptions.", f"Estimated net profit is {money(float(winner_row['estimated_net_profit']), decimals=0)}.", "This option has the highest estimated net profit among the three strategies." if float(winner_row["estimated_net_profit"]) > 0 else "All three strategies have non-positive estimated net profit.")
    st.caption("Estimated retained customers, revenue, margin, and profit are retrospective estimates, not realised intervention results or causal lift.")

elif page == "Profitability Analysis":
    st.subheader("Profitability analysis")
    st.caption("All values are retrospective estimates from the June 2011 final out-of-time sample, not realised business profit.")
    st.subheader("Customer-bootstrap 95% confidence intervals")
    intervals = view["intervals"].copy()
    intervals["policy"] = intervals["policy"].map(POLICY_LABELS)
    st.dataframe(intervals[["policy", "point_estimated_net_profit", "lower_95pct", "upper_95pct", "bootstrap_iterations"]].rename(columns={"policy": "Policy", "point_estimated_net_profit": "Estimated profit ($)", "lower_95pct": "Lower 95% ($)", "upper_95pct": "Upper 95% ($)", "bootstrap_iterations": "Replicates"}).style.format({"Estimated profit ($)": "${:,.2f}", "Lower 95% ($)": "${:,.2f}", "Upper 95% ($)": "${:,.2f}"}), width="stretch", hide_index=True)
    render_profit_intervals(view["intervals"])
    st.subheader("Save-rate × gross-margin break-even heatmap")
    st.write("Heatmaps hold each policy’s active selected customers fixed while varying save rate and gross margin. The black contour marks zero estimated profit; the × marks active assumptions.")
    tabs = st.tabs([POLICY_LABELS[p] for p in ("heuristic", "churn_only", "expected_value")])
    for tab, policy in zip(tabs, ("heuristic", "churn_only", "expected_value")):
        with tab:
            render_heatmap(view["profit_grids"][policy], save_rate_pct / 100, margin_pct / 100)
            st.dataframe(view["profit_grids"][policy].style.format("${:,.0f}"), width="stretch")
    st.subheader("Business recommendation")
    render_business_callout(f"Use {POLICY_LABELS[winner]} targeting" if float(winner_row["estimated_net_profit"]) > 0 else "No policy is profitable under these settings", f"Contact {selected_count:,} customers for {money(float(winner_row['campaign_expenditure']), decimals=0)}." if float(winner_row["estimated_net_profit"]) > 0 else "Do not launch a campaign under the current assumptions.", f"Estimated net profit is {money(float(winner_row['estimated_net_profit']), decimals=0)}.", "This policy has the highest estimated net profit under the current assumptions." if float(winner_row["estimated_net_profit"]) > 0 else "All three strategies have non-positive estimated net profit.", figures=[("Estimated net profit", money(float(winner_row["estimated_net_profit"]), decimals=0)), ("Campaign expenditure", money(float(winner_row["campaign_expenditure"]), decimals=0)), ("Return on spend", f"{(float(winner_row['estimated_net_profit']) / float(winner_row['campaign_expenditure']) * 100) if float(winner_row['campaign_expenditure']) else 0:.0f}%")])

