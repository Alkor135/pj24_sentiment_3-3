from pathlib import Path
import pickle

import pandas as pd
import pytest

from sentiment_lab.sentiment_analysis import (
    build_prompt,
    ensure_prompt_metadata_compatible,
    parse_sentiment_strict,
    round_half_away_from_zero,
)


def test_round_half_away_from_zero_matches_old_project_behavior() -> None:
    assert round_half_away_from_zero(2.5) == 3
    assert round_half_away_from_zero(-2.5) == -3
    assert round_half_away_from_zero(2.49) == 2
    assert round_half_away_from_zero(-2.49) == -2


def test_parse_sentiment_strict_clamps_to_configured_range() -> None:
    assert parse_sentiment_strict("2.6", scale_min=-3, scale_max=3) == 3
    assert parse_sentiment_strict("-3.9", scale_min=-3, scale_max=3) == -3
    assert parse_sentiment_strict("4", scale_min=-3, scale_max=3) == 3
    assert parse_sentiment_strict("ответ: 2", scale_min=-3, scale_max=3) is None


def test_build_prompt_supports_project_placeholders() -> None:
    prompt = build_prompt(
        "Модель {ollama_model} оценивает {ticker}/{ticker_lc}/{model_dir}: {news_text}",
        ticker="MIX",
        ticker_lc="mix",
        model_dir="gemma3_12b",
        ollama_model="gemma3:12b",
        news_text="Новость",
    )

    assert prompt == "Модель gemma3:12b оценивает MIX/mix/gemma3_12b: Новость"


def test_ensure_prompt_metadata_accepts_same_hash(tmp_path: Path) -> None:
    pkl_path = tmp_path / "sentiment_scores.pkl"
    df = pd.DataFrame([{"prompt_id": "baseline_3", "prompt_hash": "abc"}])
    with pkl_path.open("wb") as file_obj:
        pickle.dump(df, file_obj)

    ensure_prompt_metadata_compatible(pkl_path, prompt_id="baseline_3", prompt_hash_value="abc")


def test_ensure_prompt_metadata_rejects_same_prompt_id_with_different_hash(tmp_path: Path) -> None:
    pkl_path = tmp_path / "sentiment_scores.pkl"
    df = pd.DataFrame([{"prompt_id": "baseline_3", "prompt_hash": "abc"}])
    with pkl_path.open("wb") as file_obj:
        pickle.dump(df, file_obj)

    with pytest.raises(ValueError, match="prompt_hash"):
        ensure_prompt_metadata_compatible(pkl_path, prompt_id="baseline_3", prompt_hash_value="different")
