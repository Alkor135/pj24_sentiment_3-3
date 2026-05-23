"""Загружает settings.yaml и строит конфигурации запусков.

Примеры запуска проверок:
    .venv\\Scripts\\python.exe -m pytest tests/test_config.py -q
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any

import yaml


PROMPT_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class SentimentSettings:
    """Хранит настройки sentiment-анализа из settings.yaml."""

    scale_min: int
    scale_max: int
    prompt_id: str
    prompt_template: str
    output_pkl_template: str
    use_cache: bool
    keep_alive: str
    ollama_timeout_seconds: int
    token_limit: int
    save_every: int
    max_retry_passes: int


@dataclass(frozen=True)
class WalkForwardSettings:
    """Хранит настройки walk-forward запуска."""

    tickers: list[str]
    models: list[str]
    backtest_start_date: str
    backtest_end_date: str | None
    train_months: int
    min_train_rows: int
    save_daily_artifacts: bool
    keep_going: bool
    model_output_dir_template: str
    summary_dir_template: str


@dataclass(frozen=True)
class ProjectSettings:
    """Хранит все секции settings.yaml в нормализованном виде."""

    raw: dict[str, Any]
    data: dict[str, Any]
    tickers: dict[str, dict[str, Any]]
    models: dict[str, dict[str, Any]]
    sentiment: SentimentSettings
    walk_forward: WalkForwardSettings


@dataclass(frozen=True)
class ModelRunConfig:
    """Описывает один запуск тикер-модель-промпт."""

    ticker_lc: str
    ticker: str
    model_dir: str
    ollama_model: str
    prompt_id: str
    quantity_test: int
    sentiment_pkl: Path
    model_output_dir: Path


def validate_prompt_id(prompt_id: str) -> str:
    """Проверяет, что prompt_id безопасен как имя папки."""

    if not PROMPT_ID_RE.fullmatch(prompt_id):
        raise ValueError("prompt_id должен содержать только латиницу, цифры, '_' или '-'")
    return prompt_id


def prompt_hash(prompt_template: str, scale_min: int, scale_max: int) -> str:
    """Возвращает короткий SHA-256 хэш активного промпта и диапазона."""

    payload = f"{scale_min}\n{scale_max}\n{prompt_template}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _require_dict(raw: dict[str, Any], key: str) -> dict[str, Any]:
    """Возвращает обязательную YAML-секцию как словарь."""

    value = raw.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"settings.yaml: секция '{key}' обязательна")
    return value


def load_project_settings(path: str | Path = "settings.yaml") -> ProjectSettings:
    """Читает settings.yaml и возвращает типизированные настройки проекта."""

    settings_path = Path(path)
    raw = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
    data = _require_dict(raw, "data")
    tickers = _require_dict(raw, "tickers")
    models = _require_dict(raw, "models")
    sentiment_raw = _require_dict(raw, "sentiment")
    wf_raw = _require_dict(raw, "walk_forward")

    sentiment = SentimentSettings(
        scale_min=int(sentiment_raw["scale_min"]),
        scale_max=int(sentiment_raw["scale_max"]),
        prompt_id=validate_prompt_id(str(sentiment_raw["prompt_id"])),
        prompt_template=str(sentiment_raw["prompt_template"]),
        output_pkl_template=str(sentiment_raw["output_pkl_template"]),
        use_cache=bool(sentiment_raw.get("use_cache", True)),
        keep_alive=str(sentiment_raw.get("keep_alive", "5m")),
        ollama_timeout_seconds=int(sentiment_raw.get("ollama_timeout_seconds", 180)),
        token_limit=int(sentiment_raw.get("token_limit", 32000)),
        save_every=int(sentiment_raw.get("save_every", 10)),
        max_retry_passes=int(sentiment_raw.get("max_retry_passes", 3)),
    )
    if sentiment.scale_min >= sentiment.scale_max:
        raise ValueError("sentiment.scale_min должен быть меньше sentiment.scale_max")

    walk_forward = WalkForwardSettings(
        tickers=[str(item) for item in wf_raw.get("tickers", [])],
        models=[str(item) for item in wf_raw.get("models", [])],
        backtest_start_date=str(wf_raw["backtest_start_date"]),
        backtest_end_date=None if wf_raw.get("backtest_end_date") in (None, "") else str(wf_raw["backtest_end_date"]),
        train_months=int(wf_raw.get("train_months", 6)),
        min_train_rows=int(wf_raw.get("min_train_rows", 20)),
        save_daily_artifacts=bool(wf_raw.get("save_daily_artifacts", False)),
        keep_going=bool(wf_raw.get("keep_going", True)),
        model_output_dir_template=str(wf_raw["model_output_dir_template"]),
        summary_dir_template=str(wf_raw["summary_dir_template"]),
    )
    return ProjectSettings(raw, data, tickers, models, sentiment, walk_forward)


def _format_template(
    template: str,
    *,
    ticker_lc: str,
    ticker: str,
    model_dir: str,
    prompt_id: str,
) -> str:
    """Подставляет стандартные значения в шаблон пути."""

    return template.format(
        ticker_lc=ticker_lc,
        ticker=ticker,
        model_dir=model_dir,
        prompt_id=prompt_id,
    )


def enabled_model_names(settings: ProjectSettings) -> list[str]:
    """Возвращает включённые модели в порядке из settings.yaml."""

    return [
        name
        for name, model in settings.models.items()
        if bool(model.get("enabled", True))
    ]


def build_model_run_configs(
    settings: ProjectSettings,
    *,
    tickers: list[str] | None = None,
    models: list[str] | None = None,
    root: Path | None = None,
) -> list[ModelRunConfig]:
    """Строит список конфигураций запусков для выбранных тикеров и моделей."""

    root = (root or Path.cwd()).resolve()
    selected_tickers = tickers or settings.walk_forward.tickers
    selected_models = enabled_model_names(settings) if not models or models == ["all"] else models
    configs: list[ModelRunConfig] = []

    for ticker_lc in selected_tickers:
        ticker_data = settings.tickers[ticker_lc]
        ticker = str(ticker_data["ticker"])
        for model_dir in selected_models:
            model_data = settings.models[model_dir]
            if not bool(model_data.get("enabled", True)):
                continue
            output_rel = _format_template(
                settings.walk_forward.model_output_dir_template,
                ticker_lc=ticker_lc,
                ticker=ticker,
                model_dir=model_dir,
                prompt_id=settings.sentiment.prompt_id,
            )
            pkl_rel = _format_template(
                settings.sentiment.output_pkl_template,
                ticker_lc=ticker_lc,
                ticker=ticker,
                model_dir=model_dir,
                prompt_id=settings.sentiment.prompt_id,
            )
            configs.append(
                ModelRunConfig(
                    ticker_lc=ticker_lc,
                    ticker=ticker,
                    model_dir=model_dir,
                    ollama_model=str(model_data["ollama_model"]),
                    prompt_id=settings.sentiment.prompt_id,
                    quantity_test=int(ticker_data.get("quantity_test", 1)),
                    sentiment_pkl=root / pkl_rel,
                    model_output_dir=root / output_rel,
                )
            )
    return configs
