"""Small reusable presentation helpers for the ANTBOX dashboard."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

POLICY_LABELS = {
    "heuristic": "Heuristic",
    "churn_only": "Churn-only",
    "expected_value": "Expected-value",
}



def render_business_callout(
    heading: str,
    action: str,
    impact: str,
    reason: str,
    figures: list[tuple[str, str]] | None = None,
    label: str = "Recommendation",
) -> None:
    """Render a consistent, business-facing recommendation callout."""
    import html

    bullets = "".join(
        f'<li><span class="callout-key">{html.escape(key)}:</span> {html.escape(value)}</li>'
        for key, value in (("Action", action), ("Impact", impact), ("Reason", reason))
    )
    figure_html = ""
    if figures:
        figure_html = '<div class="recommendation-figures">' + "".join(
            f'<div><span>{html.escape(name)}</span><strong>{html.escape(value)}</strong></div>'
            for name, value in figures
        ) + '</div>'
    st.markdown(
        f'<section class="business-callout"><div class="callout-label">{html.escape(label)}</div>'
        f'<div class="callout-heading">{html.escape(heading)}</div>'
        f'<ul>{bullets}</ul>{figure_html}</section>',
        unsafe_allow_html=True,
    )

def money(value: float, decimals: int = 2) -> str:
    return f"${value:,.{decimals}f}"


def render_profit_intervals(intervals: pd.DataFrame) -> None:
    order = ["heuristic", "churn_only", "expected_value"]
    rows = intervals.set_index("policy").loc[order]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(rows))
    ax.hlines(y, rows["lower_95pct"], rows["upper_95pct"], color="#39918C", linewidth=4)
    ax.scatter(rows["point_estimated_net_profit"], y, color="#E59F45", s=65, zorder=3)
    ax.axvline(0, color="#344054", linestyle="--", linewidth=1)
    ax.set_yticks(y, [POLICY_LABELS[p] for p in order])
    ax.set_xlabel("Estimated net profit ($)")
    ax.set_title("Point estimate and customer-bootstrap 95% interval")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def render_heatmap(grid: pd.DataFrame, save_rate: float, gross_margin: float) -> None:
    values = grid.to_numpy(dtype=float)
    rates = grid.index.to_numpy(dtype=float) * 100
    margins = grid.columns.to_numpy(dtype=float) * 100
    limit = max(float(np.abs(values).max()), 1.0)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    image = ax.imshow(values, origin="lower", aspect="auto", cmap="RdYlGn", vmin=-limit, vmax=limit)
    if values.min() <= 0 <= values.max():
        ax.contour(margins, rates, values, levels=[0], colors="#1F2937", linewidths=1.7)
    ax.scatter([gross_margin * 100], [save_rate * 100], marker="x", s=95, linewidths=2.5, color="#101828", label="Active assumptions")
    ax.set_xticks(np.arange(len(margins)), [f"{v:g}%" for v in margins], rotation=45)
    ax.set_yticks(np.arange(len(rates)), [f"{v:g}%" for v in rates])
    ax.set_xlabel("Gross margin")
    ax.set_ylabel("Save rate")
    ax.set_title("Retrospective estimated net profit by assumptions")
    ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(image, ax=ax, label="Estimated net profit ($)")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

