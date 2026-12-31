"""Train the two approved churn models using historical snapshots only."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:  # package import in tests, sibling import when run as a script
    from .backtesting import PREDICTIVE_FEATURE_COLUMNS
except ImportError:  # pragma: no cover - exercised by src/run_pipeline.py
    from backtesting import PREDICTIVE_FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SNAPSHOT_PATH = PROJECT_ROOT / "data" / "processed" / "backtest_snapshots.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
LABEL_COLUMN = "churn_90d"
ROLE_COLUMN = "snapshot_role"
IDENTIFIER_COLUMNS = ("customer_id", "snapshot_date", "snapshot_role")


def validate_snapshot_data(snapshots: pd.DataFrame) -> None:
    """Reject malformed modelling data before fitting or prediction."""
    required = {*PREDICTIVE_FEATURE_COLUMNS, LABEL_COLUMN, *IDENTIFIER_COLUMNS}
    missing = required.difference(snapshots.columns)
    if missing:
        raise ValueError(f"Snapshot data is missing required columns: {', '.join(sorted(missing))}")
    if snapshots.empty:
        raise ValueError("Snapshot data is empty.")
    if snapshots[list(PREDICTIVE_FEATURE_COLUMNS)].isna().any().any():
        raise ValueError("Predictive features contain missing values.")
    values = snapshots[list(PREDICTIVE_FEATURE_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Predictive features contain non-finite values.")
    if not snapshots[LABEL_COLUMN].isin([0, 1]).all():
        raise ValueError("Churn labels must contain only binary values 0 and 1.")
    if snapshots["customer_id"].isna().any() or snapshots["snapshot_date"].isna().any():
        raise ValueError("Customer IDs and snapshot dates must not be missing.")
    invalid_roles = set(snapshots[ROLE_COLUMN].dropna().unique()) - {"training", "final_test"}
    if invalid_roles or snapshots[ROLE_COLUMN].isna().any():
        raise ValueError(f"Snapshot roles must be 'training' or 'final_test'; found {sorted(invalid_roles)}.")
    if snapshots.duplicated(["snapshot_date", "customer_id"]).any():
        raise ValueError("Snapshot data contains duplicate customer rows for a snapshot date.")


def build_model_pipelines() -> dict[str, Pipeline]:
    """Return the two approved, reproducibly configured ML pipelines."""
    logistic = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            alpha=1.0,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=2000,
        )),
    ])
    gradient_boosting = Pipeline([
        ("classifier", GradientBoostingClassifier(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=20,
            random_state=42,
        )),
    ])
    return {
        "logistic_regression": logistic,
        "gradient_boosting": gradient_boosting,
    }


def train_models(
    snapshots: pd.DataFrame,
    model_dir: Path | None = DEFAULT_MODEL_DIR,
    model_factory: Callable[[], dict[str, Any]] = build_model_pipelines,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit approved ML pipelines on training-role rows only and optionally save them."""
    validate_snapshot_data(snapshots)
    training = snapshots.loc[snapshots[ROLE_COLUMN].eq("training")].copy()
    final_test = snapshots.loc[snapshots[ROLE_COLUMN].eq("final_test")]
    if training.empty:
        raise ValueError("No training snapshots are available for model fitting.")
    if final_test.empty:
        raise ValueError("No final-test snapshot is available for out-of-time evaluation.")
    if pd.to_datetime(final_test["snapshot_date"]).dt.normalize().nunique() != 1:
        raise ValueError("Model training expects exactly one final-test snapshot date.")
    if set(training.index).intersection(final_test.index):
        raise AssertionError("Training and final-test rows overlap.")

    X_train = training.loc[:, list(PREDICTIVE_FEATURE_COLUMNS)]
    y_train = training[LABEL_COLUMN].astype(int)
    models = model_factory()
    expected_models = {"logistic_regression", "gradient_boosting"}
    if set(models) != expected_models:
        raise ValueError(f"Model factory must return exactly {sorted(expected_models)}.")
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        if model_dir is not None:
            model_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, model_dir / f"{model_name}_pipeline.joblib")

    audit = {
        "training_rows": len(training),
        "training_snapshot_dates": sorted(
            pd.to_datetime(training["snapshot_date"]).dt.strftime("%Y-%m-%d").unique().tolist()
        ),
        "final_test_rows_excluded_from_fit": len(final_test),
        "final_test_excluded_from_fit": True,
        "feature_columns": list(PREDICTIVE_FEATURE_COLUMNS),
    }
    return models, audit
