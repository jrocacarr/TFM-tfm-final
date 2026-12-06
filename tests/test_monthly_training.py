import numpy as np
import pandas as pd

from epipred.monthly_training import (
    prepare_monthly_splits,
    regression_metrics,
    country_bootstrap_ci,
)


def test_monthly_split_applies_one_month_purge():
    df = pd.DataFrame({
        "iso3": ["ESP"] * 4,
        "date": pd.to_datetime([
            "2022-10-01",
            "2022-11-01",
            "2022-12-01",
            "2023-01-01",
        ]),
        "year": [2022, 2022, 2022, 2023],
        "target": [1.0, 2.0, 3.0, 4.0],
    })

    config = {
        "target": {"column": "target"},
        "validation": {
            "time_column": "date",
            "group_column": "iso3",
            "train_years": [2022],
            "train_end_exclusive": "2022-12-01",
            "test_years": [2023],
            "purge_months": 1,
        },
    }

    train, test = prepare_monthly_splits(df, config)

    assert train["date"].max() == pd.Timestamp("2022-11-01")
    assert test["date"].min() == pd.Timestamp("2023-01-01")
    assert len(train) == 2
    assert len(test) == 1


def test_regression_metrics_are_correct():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 2.0])

    metrics = regression_metrics(y_true, y_pred)

    assert metrics["n"] == 3
    assert metrics["mae"] > 0
    assert metrics["rmse"] > 0
    assert metrics["r2"] < 1


def test_country_bootstrap_returns_ordered_intervals():
    y_true = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    y_pred = np.array([1, 2, 2, 4, 4, 6], dtype=float)
    groups = np.array(["A", "A", "B", "B", "C", "C"])

    ci = country_bootstrap_ci(
        y_true,
        y_pred,
        groups,
        repetitions=30,
        random_state=42,
    )

    assert ci["mae_ci_low"] <= ci["mae_ci_high"]
    assert ci["rmse_ci_low"] <= ci["rmse_ci_high"]
