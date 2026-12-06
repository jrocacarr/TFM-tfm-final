
import pandas as pd

from epipred.weekly_training import prepare_weekly_splits


def test_weekly_split_applies_four_week_purge():

    df = pd.DataFrame({
        "iso3": ["ESP"] * 5,
        "week_start": pd.to_datetime([
            "2022-11-28",
            "2022-12-05",
            "2022-12-12",
            "2022-12-19",
            "2023-01-02",
        ]),
        "year": [2022, 2022, 2022, 2022, 2023],
        "target": [1.0, 2.0, 3.0, 4.0, 5.0],
    })

    config = {
        "target": {"column": "target"},
        "validation": {
            "time_column": "week_start",
            "group_column": "iso3",
            "train_years": [2022],
            "train_end_inclusive": "2022-12-05",
            "test_years": [2023],
            "purge_weeks": 4,
        },
    }

    train, test = prepare_weekly_splits(df, config)

    assert train["week_start"].max() == pd.Timestamp("2022-12-05")
    assert test["week_start"].min() == pd.Timestamp("2023-01-02")
    assert len(train) == 2
    assert len(test) == 1
