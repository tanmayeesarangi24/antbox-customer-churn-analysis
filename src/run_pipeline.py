"""Run Part A data cleaning and descriptive customer feature generation."""

from __future__ import annotations

from data_cleaning import run_cleaning
from customer_features import write_customer_features
from backtesting import run_backtesting
from model_evaluation import run_model_evaluation
from targeting import run_targeting


def main() -> None:
    cleaned, _ = run_cleaning()
    write_customer_features(cleaned)
    snapshots, _ = run_backtesting()
    run_model_evaluation(snapshots)
    run_targeting()
    print("Part A, Part B, Part C, and Part D pipeline complete.")


if __name__ == "__main__":
    main()
