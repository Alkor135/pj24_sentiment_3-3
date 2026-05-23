from datetime import date

import pandas as pd

from sentiment_lab import walk_forward_core as core


def test_sentiment_values_uses_configured_range() -> None:
    assert core.sentiment_values(-3, 3) == [-3, -2, -1, 0, 1, 2, 3]


def test_group_by_sentiment_fills_missing_values_in_scale() -> None:
    trades = pd.DataFrame([{"sentiment": -1, "pnl": 10}, {"sentiment": 2, "pnl": -5}])

    grouped = core.group_by_sentiment(trades, scale_min=-3, scale_max=3)

    assert grouped["sentiment"].tolist() == [-3, -2, -1, 0, 1, 2, 3]
    assert grouped.loc[grouped["sentiment"] == -1, "total_pnl"].iloc[0] == 10
    assert grouped.loc[grouped["sentiment"] == 0, "trades"].iloc[0] == 0


def test_training_window_excludes_test_day() -> None:
    start, end = core.training_window_for(date(2025, 4, 1), train_months=6)

    assert start == date(2024, 10, 1)
    assert end == date(2025, 3, 31)


def test_run_walk_forward_day_uses_training_only_and_dynamic_scale() -> None:
    indexed = pd.DataFrame(
        {"sentiment": [1, -1, -1, 1], "next_body": [10, 12, 7, -1000]},
        index=[date(2024, 10, 2), date(2024, 10, 3), date(2025, 4, 1), date(2025, 4, 2)],
    )

    day = core.run_walk_forward_day(
        indexed=indexed,
        ticker="RTS",
        model_dir="gemma3_12b",
        sentiment_model="gemma3:12b",
        prompt_id="baseline_3",
        quantity=1,
        test_date=date(2025, 4, 1),
        train_months=6,
        min_train_rows=2,
        scale_min=-3,
        scale_max=3,
    )

    assert day.summary["status"] == "ok"
    assert day.summary["train_rows"] == 2
    assert day.trade is not None
    assert day.trade["action"] == "invert"
    assert day.trade["direction"] == "LONG"
    assert len(day.rules or []) == 7
