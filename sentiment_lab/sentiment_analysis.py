"""Собирает sentiment-оценки новостей через локальные модели Ollama.

Примеры запуска:
    .venv\\Scripts\\python.exe -m sentiment_lab.sentiment_analysis
    .venv\\Scripts\\python.exe -m sentiment_lab.sentiment_analysis --tickers mix,rts --models all

На первом шаге модуль содержит базовые утилиты парсинга и защиты PKL;
полный CLI расчёта добавляется отдельной задачей.
"""

from __future__ import annotations

import math
from pathlib import Path
import pickle
import re

import pandas as pd


STRICT_NUMBER_REGEX = re.compile(r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*$")


def round_half_away_from_zero(value: float) -> int:
    """Округляет число до ближайшего целого по правилу half away from zero."""

    if value >= 0:
        return math.floor(value + 0.5)
    return math.ceil(value - 0.5)


def parse_sentiment_strict(response: str, *, scale_min: int, scale_max: int) -> int | None:
    """Строго парсит ответ модели как одно число в заданном диапазоне."""

    if not response:
        return None
    match = STRICT_NUMBER_REGEX.fullmatch(response)
    if not match:
        return None
    value = match.group(1).replace(",", ".")
    try:
        score = float(value)
    except ValueError:
        return None
    rounded = round_half_away_from_zero(score)
    return max(min(rounded, scale_max), scale_min)


def build_prompt(
    prompt_template: str,
    *,
    ticker: str,
    ticker_lc: str,
    model_dir: str,
    ollama_model: str,
    news_text: str,
) -> str:
    """Подставляет проектные плейсхолдеры в шаблон промпта."""

    return prompt_template.format(
        ticker=ticker,
        ticker_lc=ticker_lc,
        model_dir=model_dir,
        ollama_model=ollama_model,
        news_text=news_text,
    )


def load_existing_results(path: Path) -> pd.DataFrame:
    """Загружает ранее сохранённые результаты из PKL или возвращает пустой DataFrame."""

    if not path.exists():
        return pd.DataFrame()
    with path.open("rb") as file_obj:
        return pd.DataFrame(pickle.load(file_obj))


def ensure_prompt_metadata_compatible(
    path: Path,
    *,
    prompt_id: str,
    prompt_hash_value: str,
) -> None:
    """Останавливает запуск, если в PKL уже лежит другой prompt_hash для prompt_id."""

    existing = load_existing_results(path)
    if existing.empty:
        return
    if "prompt_id" not in existing.columns or "prompt_hash" not in existing.columns:
        raise ValueError(f"{path} не содержит prompt_id/prompt_hash; пересоздай файл для нового проекта")

    conflicts = existing[
        (existing["prompt_id"].astype(str) == prompt_id)
        & (existing["prompt_hash"].astype(str) != prompt_hash_value)
    ]
    if not conflicts.empty:
        raise ValueError(
            f"{path}: prompt_id={prompt_id!r} уже существует с другим prompt_hash. "
            "Измени prompt_id или пересоздай файл для нового эксперимента."
        )
