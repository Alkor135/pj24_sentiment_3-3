from pathlib import Path

import pytest
import yaml

from sentiment_lab.config import (
    ModelRunConfig,
    build_model_run_configs,
    load_project_settings,
    prompt_hash,
    validate_prompt_id,
)


def _write_settings(tmp_path: Path) -> Path:
    settings = {
        "project": {"name": "pj24_sentiment_3-3"},
        "data": {
            "markdown_root": str(tmp_path / "md"),
            "quote_db_template": str(tmp_path / "{ticker}_day.db"),
        },
        "tickers": {
            "mix": {"ticker": "MIX", "quantity_test": 1, "notional_capital": 105000},
            "rts": {"ticker": "RTS", "quantity_test": 1, "notional_capital": 90000},
        },
        "sentiment": {
            "scale_min": -3,
            "scale_max": 3,
            "prompt_id": "baseline_3",
            "prompt_template": "Оцени {ticker}: {news_text}",
            "output_pkl_template": "results/{ticker_lc}/{model_dir}/{prompt_id}/sentiment_scores.pkl",
            "use_cache": True,
            "keep_alive": "5m",
            "ollama_timeout_seconds": 180,
            "token_limit": 32000,
            "save_every": 10,
            "max_retry_passes": 3,
        },
        "models": {
            "gemma3_12b": {"enabled": True, "ollama_model": "gemma3:12b"},
            "disabled_model": {"enabled": False, "ollama_model": "disabled:model"},
        },
        "walk_forward": {
            "tickers": ["mix", "rts"],
            "models": [],
            "backtest_start_date": "2025-08-01",
            "backtest_end_date": None,
            "train_months": 6,
            "min_train_rows": 20,
            "save_daily_artifacts": False,
            "keep_going": True,
            "model_output_dir_template": "results/{ticker_lc}/{model_dir}/{prompt_id}",
            "summary_dir_template": "results/_summary/{prompt_id}",
        },
    }
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(settings, allow_unicode=True), encoding="utf-8")
    return path


def test_load_project_settings_reads_required_sections(tmp_path: Path) -> None:
    settings_path = _write_settings(tmp_path)

    settings = load_project_settings(settings_path)

    assert settings.sentiment.prompt_id == "baseline_3"
    assert settings.sentiment.scale_min == -3
    assert settings.sentiment.scale_max == 3
    assert settings.sentiment.token_limit == 32000
    assert sorted(settings.tickers) == ["mix", "rts"]


def test_validate_prompt_id_accepts_safe_folder_names() -> None:
    assert validate_prompt_id("baseline_3") == "baseline_3"
    assert validate_prompt_id("prompt-01") == "prompt-01"


def test_validate_prompt_id_rejects_unsafe_folder_names() -> None:
    with pytest.raises(ValueError, match="prompt_id"):
        validate_prompt_id("../bad")
    with pytest.raises(ValueError, match="prompt_id"):
        validate_prompt_id("bad space")


def test_prompt_hash_changes_when_template_or_scale_changes() -> None:
    first = prompt_hash("A {news_text}", -3, 3)
    second = prompt_hash("B {news_text}", -3, 3)
    third = prompt_hash("A {news_text}", -10, 10)

    assert first != second
    assert first != third
    assert len(first) == 16


def test_build_model_run_configs_uses_results_ticker_model_prompt_order(tmp_path: Path) -> None:
    settings = load_project_settings(_write_settings(tmp_path))

    configs = build_model_run_configs(
        settings,
        tickers=["mix"],
        models=["gemma3_12b"],
        root=tmp_path,
    )

    assert configs == [
        ModelRunConfig(
            ticker_lc="mix",
            ticker="MIX",
            model_dir="gemma3_12b",
            ollama_model="gemma3:12b",
            prompt_id="baseline_3",
            quantity_test=1,
            sentiment_pkl=tmp_path / "results" / "mix" / "gemma3_12b" / "baseline_3" / "sentiment_scores.pkl",
            model_output_dir=tmp_path / "results" / "mix" / "gemma3_12b" / "baseline_3",
        )
    ]
