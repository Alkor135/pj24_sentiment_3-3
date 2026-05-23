from pathlib import Path
import pickle

import pandas as pd
import pytest

from sentiment_lab.config import ModelRunConfig, SentimentSettings
from sentiment_lab.sentiment_analysis import (
    build_prompt,
    ensure_prompt_metadata_compatible,
    parse_ollama_processor_status,
    parse_sentiment_strict,
    process_markdown_files,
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


def test_parse_ollama_processor_status_reports_cpu_gpu_split() -> None:
    ps_output = "\n".join(
        [
            "NAME             ID              SIZE      PROCESSOR          UNTIL",
            "gemma3:12b       abc123          8.1 GB    48%/52% CPU/GPU   4 minutes from now",
            "qwen3:14b        def456          9.3 GB    100% GPU          5 minutes from now",
            "gpt-oss:20b      ghi789          13 GB     100% CPU          5 minutes from now",
        ]
    )

    assert parse_ollama_processor_status(ps_output, "gemma3:12b") == "CPU 48% / GPU 52%"
    assert parse_ollama_processor_status(ps_output, "qwen3:14b") == "CPU 0% / GPU 100%"
    assert parse_ollama_processor_status(ps_output, "gpt-oss:20b") == "CPU 100% / GPU 0%"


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


def test_process_markdown_files_writes_prompt_metadata_and_market_features(tmp_path: Path) -> None:
    md_dir = tmp_path / "md"
    md_dir.mkdir()
    md_file = md_dir / "2025-09-01.md"
    md_file.write_text("Нефть растёт", encoding="utf-8")
    output_pkl = tmp_path / "results" / "mix" / "gemma3_12b" / "baseline_3" / "sentiment_scores.pkl"

    config = ModelRunConfig(
        ticker_lc="mix",
        ticker="MIX",
        model_dir="gemma3_12b",
        ollama_model="gemma3:12b",
        prompt_id="baseline_3",
        quantity_test=1,
        sentiment_pkl=output_pkl,
        model_output_dir=output_pkl.parent,
    )
    sentiment = SentimentSettings(
        scale_min=-3,
        scale_max=3,
        prompt_id="baseline_3",
        prompt_template="Оцени {ticker}: {news_text}",
        output_pkl_template="results/{ticker_lc}/{model_dir}/{prompt_id}/sentiment_scores.pkl",
        use_cache=True,
        keep_alive="5m",
        ollama_timeout_seconds=180,
        token_limit=32000,
        save_every=10,
        max_retry_passes=0,
    )

    def fake_run_ollama(*, model: str, prompt: str, keep_alive: str, timeout: int) -> str:
        assert model == "gemma3:12b"
        assert "Нефть растёт" in prompt
        return "2"

    df = process_markdown_files(
        config=config,
        sentiment_settings=sentiment,
        markdown_dir=md_dir,
        quote_db_path=None,
        run_ollama_func=fake_run_ollama,
    )

    assert output_pkl.exists()
    assert df.loc[0, "ticker"] == "MIX"
    assert df.loc[0, "model_dir"] == "gemma3_12b"
    assert df.loc[0, "prompt_id"] == "baseline_3"
    assert df.loc[0, "sentiment"] == 2
    assert df.loc[0, "body"] is None
    assert df.loc[0, "next_body"] is None


def test_process_markdown_files_prints_model_status_and_checkpoint(tmp_path: Path) -> None:
    md_dir = tmp_path / "md"
    md_dir.mkdir()
    for day in ("2025-09-01", "2025-09-02"):
        (md_dir / f"{day}.md").write_text(f"Новость {day}", encoding="utf-8")
    output_pkl = tmp_path / "results" / "mix" / "gemma3_12b" / "baseline_3" / "sentiment_scores.pkl"
    config = ModelRunConfig(
        ticker_lc="mix",
        ticker="MIX",
        model_dir="gemma3_12b",
        ollama_model="gemma3:12b",
        prompt_id="baseline_3",
        quantity_test=1,
        sentiment_pkl=output_pkl,
        model_output_dir=output_pkl.parent,
    )
    sentiment = SentimentSettings(
        scale_min=-3,
        scale_max=3,
        prompt_id="baseline_3",
        prompt_template="Оцени {ticker}: {news_text}",
        output_pkl_template="results/{ticker_lc}/{model_dir}/{prompt_id}/sentiment_scores.pkl",
        use_cache=True,
        keep_alive="5m",
        ollama_timeout_seconds=180,
        token_limit=32000,
        save_every=2,
        max_retry_passes=0,
    )
    messages: list[str] = []

    process_markdown_files(
        config=config,
        sentiment_settings=sentiment,
        markdown_dir=md_dir,
        quote_db_path=None,
        run_ollama_func=lambda **_: "1",
        processor_status_func=lambda _: "CPU 25% / GPU 75%",
        console_func=messages.append,
        show_progress=False,
    )

    assert any("[MODEL]" in message and "CPU 25% / GPU 75%" in message for message in messages)
    assert any("[CHECKPOINT]" in message and "2 обработано" in message for message in messages)
