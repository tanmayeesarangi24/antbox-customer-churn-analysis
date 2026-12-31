"""Prospective retention targeting and retrospective policy evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SNAPSHOT_PATH = PROJECT_ROOT / "data" / "processed" / "backtest_snapshots.csv"
DEFAULT_TRANSACTION_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_transactions.csv"
DEFAULT_PREDICTION_PATH = PROJECT_ROOT / "outputs" / "model_predictions.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "targeting_policy_comparison.md"
FINAL_CUTOFF = pd.Timestamp("2011-06-01")
CHURN_PROBABILITY_MODEL = "logistic_regression"
POLICIES = ("heuristic", "churn_only", "expected_value")


@dataclass(frozen=True)
class CampaignConfig:
    """User-controlled budget and intervention assumptions for one campaign run."""

    budget_mode: str
    targeting_percentage: float | None = None
    quarterly_campaign_budget: float | None = None
    retention_cost_per_customer: float = 15.0
    save_rate: float = 0.25
    gross_margin: float = 0.30

    def __post_init__(self) -> None:
        if self.budget_mode not in {"percentage", "fixed"}:
            raise ValueError("budget_mode must be either 'percentage' or 'fixed'.")
        if self.targeting_percentage is not None and (
            not np.isfinite(self.targeting_percentage) or not 0 <= self.targeting_percentage <= 100
        ):
            raise ValueError("targeting_percentage must be between 0 and 100.")
        if self.quarterly_campaign_budget is not None and (
            not np.isfinite(self.quarterly_campaign_budget) or self.quarterly_campaign_budget < 0
        ):
            raise ValueError("quarterly_campaign_budget must be finite and nonnegative.")
        if self.budget_mode == "percentage" and self.targeting_percentage is None:
            raise ValueError("targeting_percentage is required in percentage budget mode.")
        if self.budget_mode == "fixed" and self.quarterly_campaign_budget is None:
            raise ValueError("quarterly_campaign_budget is required in fixed budget mode.")
        if not np.isfinite(self.retention_cost_per_customer) or self.retention_cost_per_customer <= 0:
            raise ValueError("retention_cost_per_customer must be a finite value greater than zero.")
        if not np.isfinite(self.save_rate) or not 0 <= self.save_rate <= 1:
            raise ValueError("save_rate must be between 0 and 1.")
        if not np.isfinite(self.gross_margin) or not 0 <= self.gross_margin <= 1:
            raise ValueError("gross_margin must be between 0 and 1.")

    def maximum_customer_count(self, eligible_customers: int) -> int:
        """Recalculate the shared customer cap for the current population/config."""
        if eligible_customers < 0:
            raise ValueError("eligible_customers cannot be negative.")
        if self.budget_mode == "percentage":
            cap = int(np.floor(eligible_customers * float(self.targeting_percentage) / 100.0))
        else:
            cap = int(np.floor(float(self.quarterly_campaign_budget) / self.retention_cost_per_customer))
        return min(eligible_customers, max(0, cap))


def default_campaign_config() -> CampaignConfig:
    """Build the replaceable pipeline-run configuration from environment inputs."""
    mode = os.getenv("ANTBOX_BUDGET_MODE", "percentage").strip().lower()
    retention_cost = float(os.getenv("ANTBOX_RETENTION_COST_PER_CUSTOMER", "15"))
    save_rate = float(os.getenv("ANTBOX_SAVE_RATE", "0.25"))
    gross_margin = float(os.getenv("ANTBOX_GROSS_MARGIN", "0.30"))
    if mode == "fixed":
        budget_text = os.getenv("ANTBOX_QUARTERLY_CAMPAIGN_BUDGET")
        if budget_text is None:
            raise ValueError(
                "Set ANTBOX_QUARTERLY_CAMPAIGN_BUDGET when ANTBOX_BUDGET_MODE=fixed."
            )
        return CampaignConfig(
            budget_mode="fixed",
            quarterly_campaign_budget=float(budget_text),
            retention_cost_per_customer=retention_cost,
            save_rate=save_rate,
            gross_margin=gross_margin,
        )
    if mode != "percentage":
        raise ValueError("ANTBOX_BUDGET_MODE must be 'percentage' or 'fixed'.")
    return CampaignConfig(
        budget_mode="percentage",
        targeting_percentage=float(os.getenv("ANTBOX_CUSTOMER_TARGET_PERCENTAGE", "10")),
        retention_cost_per_customer=retention_cost,
        save_rate=save_rate,
        gross_margin=gross_margin,
    )


def calculate_expected_net_value(
    predicted_churn_probability: float | np.ndarray,
    expected_spend: float | np.ndarray,
    config: CampaignConfig,
) -> float | np.ndarray:
    """Apply P(churn) * save rate * margin * spend - retention cost."""
    probability = np.asarray(predicted_churn_probability, dtype=float)
    spend = np.asarray(expected_spend, dtype=float)
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Predicted churn probabilities must be finite values between 0 and 1.")
    if not np.isfinite(spend).all() or (spend < 0).any():
        raise ValueError("Expected spend must be finite and nonnegative.")
    value = probability * config.save_rate * config.gross_margin * spend - config.retention_cost_per_customer
    return float(value) if value.ndim == 0 else value


def prepare_targeting_population(
    snapshots: pd.DataFrame,
    transactions: pd.DataFrame,
    model_predictions: pd.DataFrame,
    config: CampaignConfig,
    cutoff: pd.Timestamp | str = FINAL_CUTOFF,
) -> pd.DataFrame:
    """Build prospective features for eligible customers without using outcomes."""
    cutoff = pd.Timestamp(cutoff).normalize()
    required_snapshot = {"snapshot_date", "snapshot_role", "customer_id", "recency_days"}
    missing = required_snapshot.difference(snapshots.columns)
    if missing:
        raise ValueError(f"Snapshots are missing required targeting columns: {', '.join(sorted(missing))}")
    required_predictions = {"snapshot_date", "snapshot_role", "customer_id", "model_name", "predicted_probability"}
    missing = required_predictions.difference(model_predictions.columns)
    if missing:
        raise ValueError(f"Predictions are missing required columns: {', '.join(sorted(missing))}")
    required_transactions = {"customer_id", "invoice_date", "line_revenue"}
    missing = required_transactions.difference(transactions.columns)
    if missing:
        raise ValueError(f"Transactions are missing required spend columns: {', '.join(sorted(missing))}")

    snapshot_dates = pd.to_datetime(snapshots["snapshot_date"]).dt.normalize()
    eligible = snapshots.loc[
        snapshot_dates.eq(cutoff) & snapshots["snapshot_role"].eq("final_test"),
        ["customer_id", "recency_days"],
    ].copy()
    if eligible.empty:
        raise ValueError(f"No eligible final-test customers found for cutoff {cutoff.date()}.")
    if eligible["customer_id"].isna().any() or eligible["customer_id"].duplicated().any():
        raise ValueError("Final-test eligible customer IDs must be present and unique.")

    prediction_dates = pd.to_datetime(model_predictions["snapshot_date"]).dt.normalize()
    churn_predictions = model_predictions.loc[
        prediction_dates.eq(cutoff)
        & model_predictions["snapshot_role"].eq("final_test")
        & model_predictions["model_name"].eq(CHURN_PROBABILITY_MODEL),
        ["customer_id", "predicted_probability"],
    ].copy()
    if churn_predictions.empty or churn_predictions["customer_id"].duplicated().any():
        raise ValueError(f"Expected one {CHURN_PROBABILITY_MODEL} probability per final-test customer.")
    probabilities = churn_predictions["predicted_probability"].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Saved final-test churn probabilities must be finite values between 0 and 1.")

    population = eligible.merge(churn_predictions, on="customer_id", how="left", validate="one_to_one")
    if population["predicted_probability"].isna().any():
        raise ValueError("A final-test customer is missing the selected ML model probability.")
    lower_bound = cutoff - pd.Timedelta(days=90)
    dated_transactions = transactions.copy()
    dated_transactions["invoice_date"] = pd.to_datetime(dated_transactions["invoice_date"], errors="coerce")
    last_90 = dated_transactions.loc[
        dated_transactions["invoice_date"].ge(lower_bound)
        & dated_transactions["invoice_date"].lt(cutoff)
        & dated_transactions["customer_id"].isin(population["customer_id"]),
        ["customer_id", "line_revenue"],
    ]
    last_90_spend = last_90.groupby("customer_id", as_index=False)["line_revenue"].sum()
    last_90_spend = last_90_spend.rename(columns={"line_revenue": "last_90_day_spend"})
    population = population.merge(last_90_spend, on="customer_id", how="left", validate="one_to_one")
    population["last_90_day_spend"] = population["last_90_day_spend"].fillna(0.0)
    population["expected_net_value"] = calculate_expected_net_value(
        population["predicted_probability"].to_numpy(dtype=float),
        population["last_90_day_spend"].to_numpy(dtype=float),
        config,
    )
    population["snapshot_date"] = cutoff
    # Deliberately return no churn label or outcome-window-derived field.
    return population.sort_values("customer_id", kind="stable").reset_index(drop=True)


def rank_and_select_customers(
    population: pd.DataFrame,
    policy: str,
    config: CampaignConfig,
) -> pd.DataFrame:
    """Rank/select a prospective population; this function accepts no labels."""
    required = {"customer_id", "recency_days", "predicted_probability", "expected_net_value"}
    missing = required.difference(population.columns)
    if missing:
        raise ValueError(f"Targeting population is missing columns: {', '.join(sorted(missing))}")
    if "churn_90d" in population.columns or "actual_churn" in population.columns:
        raise ValueError("Outcome labels are not allowed in prospective policy ranking.")
    if policy not in POLICIES:
        raise ValueError(f"Unknown targeting policy: {policy!r}.")
    if population["customer_id"].isna().any():
        raise ValueError("Prospective customer IDs must be present.")
    if not np.isfinite(population["predicted_probability"].to_numpy(dtype=float)).all():
        raise ValueError("Predicted churn probabilities must be finite values between 0 and 1.")
    probs = population["predicted_probability"].to_numpy(dtype=float)
    if ((probs < 0) | (probs > 1)).any():
        raise ValueError("Predicted churn probabilities must be between 0 and 1.")

    score_column = {
        "heuristic": "recency_days",
        "churn_only": "predicted_probability",
        "expected_value": "expected_net_value",
    }[policy]
    ascending = policy == "customer_id"
    ranked = population.sort_values(
        [score_column, "customer_id"],
        ascending=[False, True],
        kind="mergesort",
    ).copy()
    ranked["customer_rank"] = np.arange(1, len(ranked) + 1)
    ranked["policy_score"] = ranked[score_column].astype(float)
    maximum_targets = config.maximum_customer_count(len(ranked))
    candidate_mask = ranked[score_column].gt(0) if policy == "expected_value" else pd.Series(True, index=ranked.index)
    candidates = ranked.loc[candidate_mask]
    selected_indices = candidates.head(maximum_targets).index
    ranked["selection_status"] = np.where(ranked.index.isin(selected_indices), "selected", "not_selected")
    ranked["selected_policy"] = policy
    ranked["maximum_customer_count"] = maximum_targets
    ranked["budget_mode"] = config.budget_mode
    ranked["targeting_percentage"] = config.targeting_percentage
    ranked["quarterly_campaign_budget"] = config.quarterly_campaign_budget
    ranked["retention_cost_per_customer"] = config.retention_cost_per_customer
    ranked["save_rate"] = config.save_rate
    ranked["gross_margin"] = config.gross_margin
    return ranked


def build_customer_recommendations(
    population: pd.DataFrame,
    config: CampaignConfig,
) -> pd.DataFrame:
    """Return per-customer ranks and selection status for exactly three policies."""
    frames = [rank_and_select_customers(population, policy, config) for policy in POLICIES]
    recommendations = pd.concat(frames, ignore_index=True)
    keep = [
        "customer_id", "snapshot_date", "selected_policy", "customer_rank", "policy_score",
        "predicted_probability", "recency_days", "last_90_day_spend", "expected_net_value",
        "selection_status", "maximum_customer_count", "budget_mode", "targeting_percentage",
        "quarterly_campaign_budget", "retention_cost_per_customer", "save_rate", "gross_margin",
    ]
    return recommendations[keep].rename(columns={"predicted_probability": "predicted_churn_probability"})


def _profit_for_selected(
    selected: pd.DataFrame,
    config: CampaignConfig,
) -> dict[str, float | int]:
    observed_churn = selected["observed_churn"].astype(int).eq(1)
    selected_churn = int(observed_churn.sum())
    selected_non_churn = int(len(selected) - selected_churn)
    estimated_retained_customers = selected_churn * config.save_rate
    estimated_retained_revenue = float(selected.loc[observed_churn, "last_90_day_spend"].sum()) * config.save_rate
    estimated_gross_margin = estimated_retained_revenue * config.gross_margin
    campaign_expenditure = len(selected) * config.retention_cost_per_customer
    return {
        "selected_customers": int(len(selected)),
        "observed_churn_customers": selected_churn,
        "observed_non_churn_customers": selected_non_churn,
        "campaign_expenditure": campaign_expenditure,
        "estimated_retained_customers": estimated_retained_customers,
        "estimated_retained_revenue": estimated_retained_revenue,
        "estimated_gross_margin": estimated_gross_margin,
        "estimated_net_profit": estimated_gross_margin - campaign_expenditure,
    }


def evaluate_policy_results(
    recommendations: pd.DataFrame,
    population: pd.DataFrame,
    final_labels: pd.DataFrame,
    config: CampaignConfig,
) -> pd.DataFrame:
    """Retrospectively score already-selected customers using final labels."""
    required = {"customer_id", "churn_90d"}
    missing = required.difference(final_labels.columns)
    if missing:
        raise ValueError(f"Final labels are missing columns: {', '.join(sorted(missing))}")
    if final_labels["customer_id"].duplicated().any() or not final_labels["churn_90d"].isin([0, 1]).all():
        raise ValueError("Final labels must have unique customer IDs and binary churn values.")
    outcome = final_labels[["customer_id", "churn_90d"]].rename(columns={"churn_90d": "observed_churn"})
    scored = recommendations.merge(outcome, on="customer_id", how="left", validate="many_to_one")
    if scored["observed_churn"].isna().any():
        raise ValueError("A recommendation customer is missing the final retrospective label.")
    eligible_churn = int(outcome["observed_churn"].sum())
    eligible_count = len(outcome)
    max_count = config.maximum_customer_count(eligible_count)
    rows: list[dict[str, Any]] = []
    for policy in POLICIES:
        policy_rows = scored.loc[scored["selected_policy"].eq(policy)]
        selected = policy_rows.loc[policy_rows["selection_status"].eq("selected")]
        profit = _profit_for_selected(selected, config)
        if config.budget_mode == "fixed":
            budget_capacity = float(config.quarterly_campaign_budget)
            utilization = 100 * profit["campaign_expenditure"] / budget_capacity if budget_capacity else 0.0
            utilization_basis = "monetary budget spent"
        else:
            utilization = 100 * profit["selected_customers"] / max_count if max_count else 0.0
            utilization_basis = "customer allocation used"
            budget_capacity = max_count * config.retention_cost_per_customer
        if profit["campaign_expenditure"] > budget_capacity + 1e-9:
            raise AssertionError(f"{policy} policy exceeds its configured campaign budget.")
        rows.append({
            "policy": policy,
            "budget_mode": config.budget_mode,
            "targeting_percentage": config.targeting_percentage,
            "quarterly_campaign_budget": config.quarterly_campaign_budget,
            "retention_cost_per_customer": config.retention_cost_per_customer,
            "save_rate": config.save_rate,
            "gross_margin": config.gross_margin,
            "eligible_customers": eligible_count,
            "eligible_observed_churn_customers": eligible_churn,
            "eligible_observed_non_churn_customers": eligible_count - eligible_churn,
            "maximum_customer_count": max_count,
            **profit,
            "budget_utilization_pct": utilization,
            "budget_utilization_basis": utilization_basis,
        })
    return pd.DataFrame(rows)


def bootstrap_profit_intervals(
    population: pd.DataFrame,
    final_labels: pd.DataFrame,
    policy_results: pd.DataFrame,
    config: CampaignConfig,
    iterations: int = 1000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Customer-bootstrap profit intervals, reranking/reselecting each replicate."""
    if iterations < 1:
        raise ValueError("iterations must be at least 1.")
    if population.empty:
        raise ValueError("Cannot bootstrap an empty eligible customer population.")
    label_map = final_labels.set_index("customer_id")["churn_90d"]
    if not population["customer_id"].isin(label_map.index).all():
        raise ValueError("Bootstrap population is missing final retrospective labels.")
    source = population.copy()
    source["observed_churn"] = source["customer_id"].map(label_map).astype(int)
    rng = np.random.default_rng(random_seed)
    profit_samples: dict[str, list[float]] = {policy: [] for policy in POLICIES}
    for _ in range(iterations):
        draw = rng.integers(0, len(source), size=len(source))
        sample = source.iloc[draw].reset_index(drop=True)
        prospective_sample = sample.drop(columns="observed_churn")
        for policy in POLICIES:
            ranked = rank_and_select_customers(prospective_sample, policy, config)
            selected_indices = ranked.index[ranked["selection_status"].eq("selected")]
            selected = sample.loc[selected_indices]
            profit = _profit_for_selected(selected, config)
            if profit["selected_customers"] > config.maximum_customer_count(len(sample)):
                raise AssertionError("Bootstrap replicate exceeded its customer allocation.")
            if config.budget_mode == "fixed" and profit["campaign_expenditure"] > float(config.quarterly_campaign_budget) + 1e-9:
                raise AssertionError("Bootstrap replicate exceeded its monetary budget.")
            profit_samples[policy].append(float(profit["estimated_net_profit"]))

    point = policy_results.set_index("policy")["estimated_net_profit"]
    rows: list[dict[str, Any]] = []
    for policy in POLICIES:
        values = np.asarray(profit_samples[policy], dtype=float)
        lower, upper = np.quantile(values, [0.025, 0.975])
        rows.append({
            "policy": policy,
            "point_estimated_net_profit": float(point[policy]),
            "lower_95pct": float(lower),
            "upper_95pct": float(upper),
            "confidence_level": 0.95,
            "bootstrap_iterations": iterations,
            "random_seed": random_seed,
            "resampling_unit": "eligible customer sampled with replacement",
        })
    return pd.DataFrame(rows)


def calculate_profit_grid(
    selected_customers: pd.DataFrame,
    save_rates: Iterable[float],
    gross_margins: Iterable[float],
    retention_cost_per_customer: float,
) -> pd.DataFrame:
    """Recalculate selected-policy profit over save-rate/margin assumptions."""
    required = {"observed_churn", "last_90_day_spend"}
    missing = required.difference(selected_customers.columns)
    if missing:
        raise ValueError(f"Selected customers are missing retrospective fields: {', '.join(sorted(missing))}")
    rates = np.asarray(list(save_rates), dtype=float)
    margins = np.asarray(list(gross_margins), dtype=float)
    if len(rates) == 0 or len(margins) == 0 or not np.isfinite(rates).all() or not np.isfinite(margins).all():
        raise ValueError("Save-rate and gross-margin grids must be non-empty and finite.")
    if ((rates < 0) | (rates > 1)).any() or ((margins < 0) | (margins > 1)).any():
        raise ValueError("Save rates and gross margins must be between 0 and 1.")
    if retention_cost_per_customer < 0:
        raise ValueError("retention_cost_per_customer cannot be negative.")
    churn_spend = float(
        selected_customers.loc[selected_customers["observed_churn"].eq(1), "last_90_day_spend"].sum()
    )
    retained_spend = churn_spend * rates[:, None] * margins[None, :]
    profit = retained_spend - len(selected_customers) * retention_cost_per_customer
    return pd.DataFrame(profit, index=rates, columns=margins)


def build_business_recommendation(policy_results: pd.DataFrame) -> str:
    """Generate a deterministic, exactly three-sentence data-based recommendation."""
    if policy_results.empty or set(policy_results["policy"]) != set(POLICIES):
        raise ValueError("Recommendation requires results for exactly the three approved policies.")
    ordered = policy_results.sort_values(
        ["estimated_net_profit", "policy"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    winner = ordered.iloc[0]
    display = {"heuristic": "Heuristic", "churn_only": "Churn-only", "expected_value": "Expected-value"}
    name = display[winner["policy"]]
    others = ordered.iloc[1:]
    if float(winner["estimated_net_profit"]) > 0:
        first = f"The {name} policy is preferred because it produced the highest estimated net profit in the June 2011 retrospective comparison."
    else:
        first = f"The {name} policy had the highest estimate, but none of the policies produced positive estimated net profit, so no campaign is recommended under these assumptions."
    comparison = " and ".join(
        f"{display[row['policy']]} at ${float(row['estimated_net_profit']):,.0f}"
        for _, row in others.iterrows()
    )
    second = (
        f"It yielded estimated net profit of ${float(winner['estimated_net_profit']):,.0f} "
        f"with campaign expenditure of ${float(winner['campaign_expenditure']):,.0f}, "
        f"compared with {comparison}."
    )
    third = "The largest risk is the assumed save rate, because retrospective estimates do not establish realised intervention lift or profit."
    return " ".join((first, second, third))


def write_bootstrap_plot(intervals: pd.DataFrame, path: Path) -> None:
    """Plot point net profit and customer-bootstrap 95% intervals."""
    ordered = intervals.set_index("policy").loc[list(POLICIES)].reset_index()
    positions = np.arange(len(ordered))
    fig, axis = plt.subplots(figsize=(8, 5))
    for position, row in zip(positions, ordered.itertuples(index=False)):
        axis.hlines(position, row.lower_95pct, row.upper_95pct, color="#3274a1", linewidth=3)
        axis.plot(row.point_estimated_net_profit, position, "o", color="#d1495b", markersize=7)
    axis.axvline(0, color="black", linestyle="--", linewidth=1, label="Break-even")
    axis.set_yticks(positions, ordered["policy"].str.replace("_", " "))
    axis.set_xlabel("Estimated net profit ($)")
    axis.set_title("Customer bootstrap 95% profit intervals")
    axis.grid(axis="x", alpha=0.25)
    axis.legend(loc="best")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_break_even_heatmap(
    selected_by_policy: dict[str, pd.DataFrame],
    config: CampaignConfig,
    path: Path,
    save_rates: np.ndarray | None = None,
    gross_margins: np.ndarray | None = None,
) -> dict[str, pd.DataFrame]:
    """Plot comparative policy profit with zero-profit contour boundary."""
    rates = np.linspace(0.0, 0.50, 11) if save_rates is None else np.asarray(save_rates, dtype=float)
    margins = np.linspace(0.0, 0.60, 13) if gross_margins is None else np.asarray(gross_margins, dtype=float)
    grids = {
        policy: calculate_profit_grid(
            selected_by_policy[policy], rates, margins, config.retention_cost_per_customer
        )
        for policy in POLICIES
    }
    values = np.concatenate([grid.to_numpy().ravel() for grid in grids.values()])
    limit = max(abs(float(values.min())), abs(float(values.max())), 1.0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    image = None
    for axis, policy in zip(axes, POLICIES):
        grid = grids[policy]
        image = axis.imshow(
            grid.to_numpy(), origin="lower", aspect="auto", cmap="RdYlGn",
            vmin=-limit, vmax=limit,
            extent=[margins.min() * 100, margins.max() * 100, rates.min() * 100, rates.max() * 100],
        )
        if grid.to_numpy().min() <= 0 <= grid.to_numpy().max():
            axis.contour(margins * 100, rates * 100, grid.to_numpy(), levels=[0], colors="black", linewidths=1.5)
        axis.set_title(policy.replace("_", " ").title())
        axis.set_xlabel("Gross margin (%)")
        axis.grid(False)
    axes[0].set_ylabel("Save rate (%)")
    fig.colorbar(image, ax=axes, label="Estimated net profit ($)", shrink=0.82, pad=0.03)
    fig.suptitle(
        f"Break-even sensitivity (cost ${config.retention_cost_per_customer:g} per selected customer)"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.07, right=0.88, bottom=0.14, top=0.84, wspace=0.14)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return grids


def write_targeting_report(
    results: pd.DataFrame,
    intervals: pd.DataFrame,
    config: CampaignConfig,
    recommendation: str,
    report_path: Path = DEFAULT_REPORT,
    heatmap_grids: dict[str, pd.DataFrame] | None = None,
    selected_by_policy: dict[str, pd.DataFrame] | None = None,
) -> None:
    """Write measured policy, bootstrap, budget, and sensitivity results."""
    policy_rows = "\n".join(
        f"| {row.policy} | {int(row.eligible_customers):,} | {int(row.selected_customers):,} | "
        f"{int(row.observed_churn_customers):,} | {int(row.observed_non_churn_customers):,} | "
        f"${row.campaign_expenditure:,.2f} | {row.estimated_retained_customers:.2f} | "
        f"${row.estimated_retained_revenue:,.2f} | ${row.estimated_gross_margin:,.2f} | "
        f"${row.estimated_net_profit:,.2f} | {row.budget_utilization_pct:.2f}% |"
        for row in results.itertuples(index=False)
    )
    interval_rows = "\n".join(
        f"| {row.policy} | ${row.point_estimated_net_profit:,.2f} | "
        f"${row.lower_95pct:,.2f} | ${row.upper_95pct:,.2f} | {row.bootstrap_iterations:,} |"
        for row in intervals.itertuples(index=False)
    )
    heatmap_rows: list[str] = []
    if heatmap_grids is not None and selected_by_policy is not None:
        for policy in POLICIES:
            values = heatmap_grids[policy].to_numpy(dtype=float)
            selected = selected_by_policy[policy]
            selected_churn_spend = float(
                selected.loc[selected["observed_churn"].eq(1), "last_90_day_spend"].sum()
            )
            boundary = (
                f"save rate * margin >= {len(selected) * config.retention_cost_per_customer / selected_churn_spend:.6f}"
                if selected_churn_spend > 0 else "no finite boundary (selected observed-churn spend is zero)"
            )
            heatmap_rows.append(
                f"| {policy} | ${selected_churn_spend:,.2f} | ${values.min():,.2f} | "
                f"${values.max():,.2f} | {int((values > 0).sum())}/{values.size} | {boundary} |"
            )
    heatmap_text = "\n".join(heatmap_rows) or "Heatmap summary was not supplied."
    report_path.parent.mkdir(parents=True, exist_ok=True)
    body = f'''# Targeting Policy Comparison

Generated from the June 2011 final out-of-time snapshot. Prospective rankings and selections were created before final labels were joined for retrospective evaluation. These profits are estimates, not realised business results.

## Campaign configuration

- Budget mode: `{config.budget_mode}`
- Customer target percentage: {config.targeting_percentage if config.targeting_percentage is not None else 'not active'}%
- Quarterly monetary budget: {f'${config.quarterly_campaign_budget:,.2f}' if config.quarterly_campaign_budget is not None else 'not active'}
- Retention cost per selected customer: ${config.retention_cost_per_customer:,.2f}
- Assumed save rate: {config.save_rate:.0%}
- Gross margin: {config.gross_margin:.0%}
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
{policy_rows}

For percentage mode, budget utilisation is the share of the common customer allocation used. For fixed mode, it is campaign expenditure divided by the monetary budget. Expected-value can use less than its cap when fewer customers have positive expected value.

## Customer-level bootstrap intervals

The 95% intervals use 1,000 bootstrap replicates with seed 42. Each replicate samples eligible customers with replacement, keeps each sampled customer's prospective features and eventual observed label together, reapplies ranking and selection under the same budget, then recalculates estimated net profit. Resampling occurs at customer level, not transaction-line level. These intervals describe sampling variability under this historical population and fixed assumptions; they are not guarantees of future or realised profit.

| Policy | Point estimate | Lower 95% | Upper 95% | Iterations |
|---|---:|---:|---:|---:|
{interval_rows}

## Break-even sensitivity

`outputs/figures/break_even_heatmap.png` uses fixed actual policy selections and observed final-test churn outcomes, varying save rate from 0% to 50% in 5-point steps and gross margin from 0% to 60% in 5-point steps. Retention cost remains ${config.retention_cost_per_customer:,.2f} per selected customer. The black contour is zero estimated net profit; green regions are positive and red regions negative. Changing save rate or margin in this sensitivity view does not re-rank or reselect customers.

| Policy | Selected observed-churn spend | Grid minimum profit | Grid maximum profit | Profitable grid cells | Break-even boundary |
|---|---:|---:|---:|---:|---|
{heatmap_text}

## Business-owner recommendation

{recommendation}

The largest methodological risks are the assumed save rate and gross margin, the last-90-day spend proxy, and the retrospective nature of applying an assumed intervention to historical churn labels. Predicted churn probability is not observed churn, and historical outcome labels do not establish causal campaign lift.

Outputs: `outputs/targeting_policy_results.csv`, `outputs/customer_targeting_recommendations.csv`, `outputs/bootstrap_profit_intervals.csv`, `outputs/figures/bootstrap_profit_comparison.png`, and `outputs/figures/break_even_heatmap.png`.
'''
    report_path.write_text(body, encoding="utf-8")


def run_targeting(
    config: CampaignConfig | None = None,
    snapshot_path: Path = DEFAULT_SNAPSHOT_PATH,
    transaction_path: Path = DEFAULT_TRANSACTION_PATH,
    prediction_path: Path = DEFAULT_PREDICTION_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Path = DEFAULT_REPORT,
    bootstrap_iterations: int = 1000,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Part D using saved Part B/C data without retraining models."""
    active_config = config if config is not None else default_campaign_config()
    for path in (snapshot_path, transaction_path, prediction_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required Part B/C input not found: {path}")
    snapshots = pd.read_csv(snapshot_path, parse_dates=["snapshot_date"])
    transactions = pd.read_csv(transaction_path, parse_dates=["invoice_date"])
    predictions = pd.read_csv(prediction_path, parse_dates=["snapshot_date"])
    population = prepare_targeting_population(snapshots, transactions, predictions, active_config)
    recommendations = build_customer_recommendations(population, active_config)
    final_snapshot = snapshots.loc[
        pd.to_datetime(snapshots["snapshot_date"]).dt.normalize().eq(FINAL_CUTOFF)
        & snapshots["snapshot_role"].eq("final_test"),
        ["customer_id", "churn_90d"],
    ].copy()
    results = evaluate_policy_results(recommendations, population, final_snapshot, active_config)
    intervals = bootstrap_profit_intervals(
        population, final_snapshot, results, active_config,
        iterations=bootstrap_iterations, random_seed=random_seed,
    )
    recommendation = build_business_recommendation(results)

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = output_dir / "figures"
    results.to_csv(output_dir / "targeting_policy_results.csv", index=False)
    recommendations.to_csv(output_dir / "customer_targeting_recommendations.csv", index=False)
    intervals.to_csv(output_dir / "bootstrap_profit_intervals.csv", index=False)
    selected_by_policy: dict[str, pd.DataFrame] = {}
    labels = final_snapshot.rename(columns={"churn_90d": "observed_churn"})
    for policy in POLICIES:
        selected = recommendations.loc[
            recommendations["selected_policy"].eq(policy)
            & recommendations["selection_status"].eq("selected"),
            ["customer_id", "last_90_day_spend"],
        ]
        selected_by_policy[policy] = selected.merge(labels, on="customer_id", validate="one_to_one")
    write_bootstrap_plot(intervals, figure_dir / "bootstrap_profit_comparison.png")
    save_rates = np.linspace(0.0, 0.50, 11)
    gross_margins = np.linspace(0.0, 0.60, 13)
    heatmap_grids = write_break_even_heatmap(
        selected_by_policy, active_config, figure_dir / "break_even_heatmap.png",
        save_rates=save_rates, gross_margins=gross_margins,
    )
    write_targeting_report(
        results, intervals, active_config, recommendation, report_path,
        heatmap_grids=heatmap_grids, selected_by_policy=selected_by_policy,
    )
    print(
        f"Targeting evaluated {len(population):,} June 2011 customers with "
        f"{active_config.budget_mode} budget mode; shared cap {active_config.maximum_customer_count(len(population)):,}."
    )
    for row in results.itertuples(index=False):
        print(
            f"{row.policy}: selected {row.selected_customers:,}, estimated net profit "
            f"${row.estimated_net_profit:,.2f}, campaign expenditure ${row.campaign_expenditure:,.2f}."
        )
    print(f"Saved policy results, recommendations, bootstrap intervals, and figures under {output_dir}.")
    print(f"Saved targeting comparison report: {report_path}")
    return results, recommendations, intervals
