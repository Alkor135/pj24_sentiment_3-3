from datetime import date
from pathlib import Path
import pickle

import pandas as pd

from sentiment_lab.config import ModelRunConfig, SentimentSettings, WalkForwardSettings
from sentiment_lab.walk_forward_run import index_by_date, load_sentiment, run_one_model


def test_load_sentiment_requires_next_body(tmp_path: Path) -> None:
    pkl_path = tmp_path / "scores.pkl"
    with pkl_path.open("wb") as file_obj:
        pickle.dump(pd.DataFrame([{"source_date": "2025-04-01", "sentiment": 1}]), file_obj)

    try:
        load_sentiment(pkl_path)
    except ValueError as exc:
        assert "next_body" in str(exc)
    else:
        raise AssertionError("load_sentiment должен был упасть без next_body")


def test_index_by_date_rejects_duplicate_dates() -> None:
    df = pd.DataFrame(
        [
            {"source_date": date(2025, 4, 1), "sentiment": 1, "next_body": 10},
            {"source_date": date(2025, 4, 1), "sentiment": -1, "next_body": 5},
        ]
    )

    try:
        index_by_date(df)
    except ValueError as exc:
        assert "несколько строк" in str(exc)
    else:
        raise AssertionError("index_by_date должен был упасть на дублях")


def test_run_one_model_writes_outputs_to_results_ticker_model_prompt(tmp_path: Path) -> None:
    pkl_path = tmp_path / "results" / "mix" / "gemma3_12b" / "baseline_3" / "sentiment_scores.pkl"
    pkl_path.parent.mkdir(parents=True)
    rows = pd.DataFrame(
        [
            {"source_date": "2025-03-30", "sentiment": 1, "next_body": 5},
            {"source_date": "2025-03-31", "sentiment": -1, "next_body": 6},
            {"source_date": "2025-04-01", "sentiment": 1, "next_body": 7},
        ]
    )
    with pkl_path.open("wb") as file_obj:
        pickle.dump(rows, file_obj)

    config = ModelRunConfig("mix", "MIX", "gemma3_12b", "gemma3:12b", "baseline_3", 1, pkl_path, pkl_path.parent)
    sentiment = SentimentSettings(-3, 3, "baseline_3", "prompt", "x", True, "5m", 180, 32000, 10, 3)
    wf = WalkForwardSettings(
        ["mix"],
        [],
        "2025-04-01",
        None,
        1,
        2,
        False,
        True,
        "results/{ticker_lc}/{model_dir}/{prompt_id}",
        "results/_summary/{prompt_id}",
    )

    summary = run_one_model(config=config, sentiment_settings=sentiment, walk_forward_settings=wf)

    assert summary["ticker"] == "MIX"
    assert (pkl_path.parent / "trades.csv").exists()
    assert (pkl_path.parent / "trades.xlsx").exists()
    assert (pkl_path.parent / "summary.json").exists()
