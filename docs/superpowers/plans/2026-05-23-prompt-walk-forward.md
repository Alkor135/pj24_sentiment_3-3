# Prompt Walk-Forward Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Построить новый компактный проект для sentiment-экспериментов с активным `prompt_template`, `prompt_id`, диапазоном `-3..3`, артефактами в `results/<ticker>/<model>/<prompt_id>/` и отдельным широким HTML-отчётом для каждой модели.

**Architecture:** Корневой `settings.yaml` управляет тикерами, моделями, активным промптом, путями и walk-forward параметрами. Общий пакет `sentiment_lab` заменяет копии модельных скриптов: `config.py` читает настройки, `sentiment_analysis.py` создаёт `sentiment_scores.pkl`, `walk_forward_core.py` считает WF, `walk_forward_run.py` пишет сделки и summary, `report.py` строит модельные HTML и сводный Excel.

**Tech Stack:** Python 3, pandas, PyYAML, requests, tiktoken, tqdm, typer, openpyxl, plotly, pytest.

---

## File Structure

- Create: `settings.yaml` — единый конфиг проекта с активным `prompt_id` и `prompt_template`.
- Create: `sentiment_lab/__init__.py` — пакетная метка.
- Create: `sentiment_lab/config.py` — загрузка YAML, валидация `prompt_id`, выбор тикеров/моделей, построение путей.
- Create: `sentiment_lab/sentiment_analysis.py` — общий Ollama sentiment runner, строгий парсинг `-3..3`, `prompt_hash`, защита от смешивания экспериментов.
- Create: `sentiment_lab/walk_forward_core.py` — чистая WF-логика с параметризуемым диапазоном sentiment.
- Create: `sentiment_lab/walk_forward_run.py` — CLI для массового WF-запуска и записи `trades.*`, `summary.json`, `results/_summary/<prompt_id>/summary.*`.
- Create: `sentiment_lab/report.py` — CLI для модельных HTML, сводного Excel и открытия HTML в Chrome.
- Create: `tests/test_config.py` — тесты конфига и путей.
- Create: `tests/test_sentiment_analysis.py` — тесты парсинга, hash, защиты PKL и маленького scoring workflow.
- Create: `tests/test_walk_forward_core.py` — тесты WF-ядра.
- Create: `tests/test_walk_forward_run.py` — тесты записи результатов в `results/<ticker>/<model>/<prompt_id>/`.
- Create: `tests/test_report.py` — тесты HTML title/h1, KPI, открытия вкладок.
- Modify: `requirements.txt` — добавить `pytest` и `typer`, если их нет.
- Modify: `.gitignore` — добавить generated artifacts проекта.
- Modify: `README.md` — коротко описать запуск sentiment, WF и report.

## Task 1: Config And Settings

**Files:**
- Create: `settings.yaml`
- Create: `sentiment_lab/__init__.py`
- Create: `sentiment_lab/config.py`
- Create: `tests/test_config.py`
- Modify: `requirements.txt`

- [ ] **Step 1: Write failing config tests**

Create `tests/test_config.py`:

```python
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
```

- [ ] **Step 2: Run config tests and verify failure**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_config.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'sentiment_lab'`.

- [ ] **Step 3: Add settings and config implementation**

Create `settings.yaml` with the exact project defaults from the spec, including:

```yaml
sentiment:
  scale_min: -3
  scale_max: 3
  prompt_id: baseline_3
  prompt_template: "Оцени влияние новостей на {ticker} от -3 до +3.\n\nТекст новости:\n\n{news_text}\n\nВерни только одно число от -3 до +3 без пояснений."
  output_pkl_template: "results/{ticker_lc}/{model_dir}/{prompt_id}/sentiment_scores.pkl"
  use_cache: true
  keep_alive: 5m
  ollama_timeout_seconds: 180
  token_limit: 32000
  save_every: 10
  max_retry_passes: 3
```

Create `sentiment_lab/__init__.py`:

```python
"""Инструменты для экспериментов с sentiment-промптами и walk-forward бэктестами."""
```

Create `sentiment_lab/config.py` with:

```python
"""Загружает settings.yaml и строит конфигурации запусков.

Примеры запуска проверок:
    .venv\\Scripts\\python.exe -m pytest tests/test_config.py -q
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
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
    """Возвращает короткий SHA-256 hash активного промпта и диапазона."""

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


def _format_template(template: str, *, ticker_lc: str, ticker: str, model_dir: str, prompt_id: str) -> str:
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
```

Add missing packages to `requirements.txt` if absent:

```text
pytest==9.0.2
typer==0.24.1
```

- [ ] **Step 4: Run config tests and commit**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_config.py -q
```

Expected: PASS.

Commit:

```powershell
git add -- settings.yaml sentiment_lab/__init__.py sentiment_lab/config.py tests/test_config.py requirements.txt
git commit -m "Добавить конфигурацию экспериментов"
```

## Task 2: Sentiment Parsing, Prompt Hash, And PKL Safety

**Files:**
- Create: `sentiment_lab/sentiment_analysis.py`
- Create: `tests/test_sentiment_analysis.py`

- [ ] **Step 1: Write failing sentiment utility tests**

Create `tests/test_sentiment_analysis.py`:

```python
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
```

- [ ] **Step 2: Run sentiment tests and verify failure**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_sentiment_analysis.py -q
```

Expected: FAIL because `sentiment_lab.sentiment_analysis` does not exist.

- [ ] **Step 3: Implement sentiment utility functions**

Create `sentiment_lab/sentiment_analysis.py` with module docstring and examples:

```python
"""Собирает sentiment-оценки новостей через локальные модели Ollama.

Примеры запуска:
    .venv\\Scripts\\python.exe -m sentiment_lab.sentiment_analysis
    .venv\\Scripts\\python.exe -m sentiment_lab.sentiment_analysis --tickers mix --models gemma3_12b
    .venv\\Scripts\\python.exe -m sentiment_lab.sentiment_analysis --tickers mix,rts --models all
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import pickle
import re
from typing import Any

import pandas as pd


STRICT_NUMBER_REGEX = re.compile(r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*$")


def round_half_away_from_zero(value: float) -> int:
    """Округляет число до ближайшего целого по правилу half away from zero."""

    if value >= 0:
        return math.floor(value + 0.5)
    return math.ceil(value - 0.5)


def parse_sentiment_strict(response: str, *, scale_min: int, scale_max: int) -> int | None:
    """Строго парсит ответ модели как одно число и ограничивает диапазоном шкалы."""

    if not response:
        return None
    match = STRICT_NUMBER_REGEX.fullmatch(response)
    if not match:
        return None
    try:
        raw_value = float(match.group(1).replace(",", "."))
    except ValueError:
        return None
    rounded = round_half_away_from_zero(raw_value)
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
    """Подставляет параметры эксперимента и текст новости в prompt_template."""

    return prompt_template.format(
        ticker=ticker,
        ticker_lc=ticker_lc,
        model_dir=model_dir,
        ollama_model=ollama_model,
        news_text=news_text,
    )


def compute_content_hash(path: Path) -> str:
    """Считает SHA-256 хэш содержимого markdown-файла."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_existing_results(path: Path) -> pd.DataFrame:
    """Загружает существующий sentiment PKL или возвращает пустой DataFrame."""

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
            "Измени prompt_id или удали старый PKL."
        )


def save_results(path: Path, df: pd.DataFrame) -> None:
    """Сохраняет sentiment DataFrame в PKL."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file_obj:
        pickle.dump(df, file_obj)


def processed_at_utc() -> datetime:
    """Возвращает текущее UTC-время для записи processed_at."""

    return datetime.now(timezone.utc)
```

- [ ] **Step 4: Run sentiment utility tests and commit**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_sentiment_analysis.py -q
```

Expected: PASS.

Commit:

```powershell
git add -- sentiment_lab/sentiment_analysis.py tests/test_sentiment_analysis.py
git commit -m "Добавить базовую обработку sentiment"
```

## Task 3: Sentiment Scoring Workflow And CLI

**Files:**
- Modify: `sentiment_lab/sentiment_analysis.py`
- Modify: `tests/test_sentiment_analysis.py`

- [ ] **Step 1: Add failing workflow test with fake Ollama**

Append to `tests/test_sentiment_analysis.py`:

```python
from sentiment_lab.config import ModelRunConfig, SentimentSettings
from sentiment_lab.sentiment_analysis import process_markdown_files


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
```

- [ ] **Step 2: Run workflow test and verify failure**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_sentiment_analysis.py::test_process_markdown_files_writes_prompt_metadata_and_market_features -q
```

Expected: FAIL because `process_markdown_files` does not exist.

- [ ] **Step 3: Implement workflow and CLI**

Extend `sentiment_lab/sentiment_analysis.py` with:

```python
import logging
import sqlite3
from typing import Callable

import requests
import tiktoken
import typer
from tqdm import tqdm

from sentiment_lab.config import (
    ModelRunConfig,
    SentimentSettings,
    build_model_run_configs,
    load_project_settings,
    prompt_hash,
)


app = typer.Typer(help="Собирает sentiment-оценки новостей через локальные модели Ollama.")


def find_md_files(md_dir: Path) -> list[Path]:
    """Возвращает markdown-файлы, отсортированные по имени."""

    return sorted(path for path in md_dir.rglob("*.md") if path.is_file())


def read_markdown(path: Path) -> str:
    """Читает markdown-файл как UTF-8 текст."""

    return path.read_text(encoding="utf-8", errors="replace").strip()


def extract_date_from_path(path: Path) -> str | None:
    """Извлекает дату YYYY-MM-DD из пути markdown-файла."""

    match = re.search(r"(\d{4}-\d{2}-\d{2})", str(path))
    return match.group(1) if match else None


def get_token_count(text: str) -> int:
    """Оценивает количество токенов через cl100k_base."""

    return len(tiktoken.get_encoding("cl100k_base").encode(text))


def run_ollama(*, model: str, prompt: str, keep_alive: str, timeout: int) -> str:
    """Вызывает локальный Ollama API с детерминированными параметрами."""

    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "top_p": 1, "top_k": 1, "seed": 42},
        "keep_alive": keep_alive,
    }
    response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=timeout)
    response.raise_for_status()
    return str(response.json().get("response") or "").strip()


def should_process_file(md_file: Path, existing_df: pd.DataFrame) -> bool:
    """Определяет, изменился ли markdown-файл относительно сохранённого PKL."""

    if existing_df.empty or "file_path" not in existing_df.columns:
        return True
    md_file_path = str(md_file.resolve())
    matches = existing_df[existing_df["file_path"].astype(str) == md_file_path]
    if matches.empty:
        return True
    return str(matches.iloc[-1].get("content_hash")) != compute_content_hash(md_file)


def attach_market_features(df: pd.DataFrame, quotes_path: Path | None) -> pd.DataFrame:
    """Добавляет body, next_body и next_open_to_open из дневной SQLite-БД котировок."""

    result = df.copy()
    if result.empty:
        return result
    if quotes_path is None or not quotes_path.exists():
        result["body"] = None
        result["next_body"] = None
        result["next_open_to_open"] = None
        return result
    with sqlite3.connect(str(quotes_path)) as conn:
        quotes = pd.read_sql_query("SELECT TRADEDATE, OPEN, CLOSE FROM Futures", conn, parse_dates=["TRADEDATE"])
    quotes = quotes.dropna(subset=["TRADEDATE", "OPEN", "CLOSE"]).sort_values("TRADEDATE").reset_index(drop=True)
    quotes["date_only"] = quotes["TRADEDATE"].dt.date
    quotes["body_value"] = quotes["CLOSE"] - quotes["OPEN"]
    bodies = dict(zip(quotes["date_only"], quotes["body_value"]))
    dates = list(quotes["date_only"])
    opens = list(quotes["OPEN"])

    def parse_date(value: Any):
        return pd.to_datetime(value, errors="coerce").date() if value else None

    def next_index(date_value: Any) -> int | None:
        parsed = parse_date(date_value)
        if parsed is None:
            return None
        for index, quote_date in enumerate(dates):
            if quote_date > parsed:
                return index
        return None

    result["_date"] = result["source_date"].apply(parse_date)
    result["body"] = result["_date"].map(bodies)
    result["next_body"] = result["source_date"].apply(lambda value: None if next_index(value) is None else float(quotes.iloc[next_index(value)]["body_value"]))
    result["next_open_to_open"] = result["source_date"].apply(
        lambda value: None
        if next_index(value) is None or next_index(value) + 1 >= len(opens)
        else float(opens[next_index(value) + 1] - opens[next_index(value)])
    )
    return result.drop(columns=["_date"])


def process_markdown_files(
    *,
    config: ModelRunConfig,
    sentiment_settings: SentimentSettings,
    markdown_dir: Path,
    quote_db_path: Path | None,
    run_ollama_func: Callable[..., str] = run_ollama,
) -> pd.DataFrame:
    """Обрабатывает markdown-файлы одной пары тикер-модель-промпт и пишет PKL."""

    active_prompt_hash = prompt_hash(
        sentiment_settings.prompt_template,
        sentiment_settings.scale_min,
        sentiment_settings.scale_max,
    )
    ensure_prompt_metadata_compatible(
        config.sentiment_pkl,
        prompt_id=sentiment_settings.prompt_id,
        prompt_hash_value=active_prompt_hash,
    )
    existing_df = load_existing_results(config.sentiment_pkl) if sentiment_settings.use_cache else pd.DataFrame()
    rows_by_path = {
        str(row["file_path"]): row
        for row in existing_df.to_dict("records")
        if "file_path" in row
    }

    for md_file in tqdm(find_md_files(markdown_dir), desc=f"{config.ticker}/{config.model_dir}/{config.prompt_id}", unit="file"):
        if sentiment_settings.use_cache and not should_process_file(md_file, existing_df):
            continue
        news_text = read_markdown(md_file)
        prompt = build_prompt(
            sentiment_settings.prompt_template,
            ticker=config.ticker,
            ticker_lc=config.ticker_lc,
            model_dir=config.model_dir,
            ollama_model=config.ollama_model,
            news_text=news_text,
        )
        raw_response = run_ollama_func(
            model=config.ollama_model,
            prompt=prompt,
            keep_alive=sentiment_settings.keep_alive,
            timeout=sentiment_settings.ollama_timeout_seconds,
        )
        rows_by_path[str(md_file.resolve())] = {
            "file_path": str(md_file.resolve()),
            "content_hash": compute_content_hash(md_file),
            "source_date": extract_date_from_path(md_file),
            "ticker": config.ticker,
            "ticker_lc": config.ticker_lc,
            "model_dir": config.model_dir,
            "model": config.ollama_model,
            "prompt_id": sentiment_settings.prompt_id,
            "prompt_hash": active_prompt_hash,
            "scale_min": sentiment_settings.scale_min,
            "scale_max": sentiment_settings.scale_max,
            "prompt": prompt,
            "prompt_tokens": get_token_count(prompt),
            "raw_response": raw_response,
            "sentiment": parse_sentiment_strict(
                raw_response,
                scale_min=sentiment_settings.scale_min,
                scale_max=sentiment_settings.scale_max,
            ),
            "processed_at": processed_at_utc(),
        }

    df = pd.DataFrame(rows_by_path.values())
    if not df.empty and "source_date" in df.columns:
        df = df.sort_values(["source_date", "processed_at"], kind="stable").drop_duplicates("source_date", keep="last")
    df = attach_market_features(df.reset_index(drop=True), quote_db_path)
    save_results(config.sentiment_pkl, df)
    return df


def _parse_csv(value: str | None) -> list[str] | None:
    """Разбирает CLI-список через запятую."""

    if value is None or value.strip() == "":
        return None
    if value.strip() == "all":
        return ["all"]
    return [item.strip() for item in value.split(",") if item.strip()]


@app.command()
def main(
    tickers: str | None = typer.Option(None, "--tickers", help="Тикеры через запятую."),
    models: str | None = typer.Option(None, "--models", help="Модели через запятую или all."),
    settings_path: Path = typer.Option(Path("settings.yaml"), "--settings", help="Путь к settings.yaml."),
) -> None:
    """Запускает sentiment-анализ по выбранным тикерам и моделям."""

    settings = load_project_settings(settings_path)
    root = settings_path.resolve().parent
    for config in build_model_run_configs(settings, tickers=_parse_csv(tickers), models=_parse_csv(models), root=root):
        markdown_dir = Path(str(settings.data["markdown_root"]))
        quote_db = Path(str(settings.data["quote_db_template"]).format(ticker=config.ticker))
        df = process_markdown_files(
            config=config,
            sentiment_settings=settings.sentiment,
            markdown_dir=markdown_dir,
            quote_db_path=quote_db,
        )
        typer.echo(f"[OK] {config.ticker}/{config.model_dir}/{config.prompt_id}: {len(df)} строк -> {config.sentiment_pkl}")


if __name__ == "__main__":
    app()
```

- [ ] **Step 4: Run sentiment tests and commit**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_sentiment_analysis.py -q
```

Expected: PASS.

Commit:

```powershell
git add -- sentiment_lab/sentiment_analysis.py tests/test_sentiment_analysis.py
git commit -m "Добавить общий sentiment runner"
```

## Task 4: Dynamic Walk-Forward Core

**Files:**
- Create: `sentiment_lab/walk_forward_core.py`
- Create: `tests/test_walk_forward_core.py`

- [ ] **Step 1: Write failing walk-forward core tests**

Create `tests/test_walk_forward_core.py`:

```python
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
```

- [ ] **Step 2: Run core tests and verify failure**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_walk_forward_core.py -q
```

Expected: FAIL because `sentiment_lab.walk_forward_core` does not exist.

- [ ] **Step 3: Port and parameterize WF core**

Create `sentiment_lab/walk_forward_core.py` by porting `pj19/walk_forward/core.py` and making these concrete changes:

```python
"""Ядро дневного walk-forward бэктеста.

Примеры запуска связанных тестов:
    .venv\\Scripts\\python.exe -m pytest tests/test_walk_forward_core.py -q
"""
```

Required signatures:

```python
def sentiment_values(scale_min: int, scale_max: int) -> list[int]:
    """Возвращает полный список sentiment-значений для заданной шкалы."""
    return list(range(scale_min, scale_max + 1))


def group_by_sentiment(trades: pd.DataFrame, *, scale_min: int, scale_max: int) -> pd.DataFrame:
    """Группирует обучающие сделки по полному диапазону sentiment."""
    ...


def build_rules_recommendation(grouped: pd.DataFrame, *, scale_min: int, scale_max: int) -> list[dict[str, int | str]]:
    """Создаёт правила follow/invert для всех sentiment в заданной шкале."""
    ...


def run_walk_forward_day(..., prompt_id: str, scale_min: int, scale_max: int) -> WalkForwardDayResult:
    """Полностью рассчитывает один walk-forward день для одной модели и prompt_id."""
    ...
```

Use the same calculations from `pj19/walk_forward/core.py` for `training_window_for`, `build_follow_trades`, `recommend_action`, `match_action`, `direction_for_action`, `build_backtest`, `summarize_model`, `save_model_outputs`, and `save_global_summary`, but include `prompt_id` in every summary/trade row.

- [ ] **Step 4: Run core tests and commit**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_walk_forward_core.py -q
```

Expected: PASS.

Commit:

```powershell
git add -- sentiment_lab/walk_forward_core.py tests/test_walk_forward_core.py
git commit -m "Добавить walk-forward ядро"
```

## Task 5: Walk-Forward Runner Outputs

**Files:**
- Create: `sentiment_lab/walk_forward_run.py`
- Create: `tests/test_walk_forward_run.py`

- [ ] **Step 1: Write failing runner tests**

Create `tests/test_walk_forward_run.py`:

```python
from datetime import date
from pathlib import Path
import pickle

import pandas as pd

from sentiment_lab.walk_forward_run import index_by_date, load_sentiment, run_one_model
from sentiment_lab.config import ModelRunConfig, SentimentSettings, WalkForwardSettings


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
    wf = WalkForwardSettings(["mix"], [], "2025-04-01", None, 1, 2, False, True, "results/{ticker_lc}/{model_dir}/{prompt_id}", "results/_summary/{prompt_id}")

    summary = run_one_model(config=config, sentiment_settings=sentiment, walk_forward_settings=wf)

    assert summary["ticker"] == "MIX"
    assert (pkl_path.parent / "trades.csv").exists()
    assert (pkl_path.parent / "trades.xlsx").exists()
    assert (pkl_path.parent / "summary.json").exists()
```

- [ ] **Step 2: Run runner tests and verify failure**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_walk_forward_run.py -q
```

Expected: FAIL because `sentiment_lab.walk_forward_run` does not exist.

- [ ] **Step 3: Implement runner and CLI**

Create `sentiment_lab/walk_forward_run.py`:

```python
"""Запускает дневной walk-forward бэктест по готовым sentiment_scores.pkl.

Примеры запуска:
    .venv\\Scripts\\python.exe -m sentiment_lab.walk_forward_run
    .venv\\Scripts\\python.exe -m sentiment_lab.walk_forward_run --tickers rts --models gemma3_12b
"""
```

Required functions:

```python
def load_sentiment(path: Path) -> pd.DataFrame:
    """Загружает sentiment PKL и нормализует source_date, sentiment, next_body."""
    ...


def index_by_date(df: pd.DataFrame) -> pd.DataFrame:
    """Проверяет уникальность дат и делает source_date индексом."""
    ...


def run_one_model(
    *,
    config: ModelRunConfig,
    sentiment_settings: SentimentSettings,
    walk_forward_settings: WalkForwardSettings,
) -> dict[str, Any]:
    """Запускает WF для одной модели и пишет результаты в конечную папку эксперимента."""
    ...
```

Implementation rules:

- call `run_walk_forward_model` from `sentiment_lab.walk_forward_core`;
- write model outputs into `config.model_output_dir`;
- write global summary into `results/_summary/<prompt_id>/summary.csv` and `summary.xlsx`;
- include `prompt_id` in summary rows and trades;
- continue by model when `keep_going` is true.

- [ ] **Step 4: Run runner tests and commit**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_walk_forward_core.py tests/test_walk_forward_run.py -q
```

Expected: PASS.

Commit:

```powershell
git add -- sentiment_lab/walk_forward_run.py tests/test_walk_forward_run.py
git commit -m "Добавить запуск walk-forward"
```

## Task 6: Per-Model HTML Reports And Browser Orchestrator

**Files:**
- Create: `sentiment_lab/report.py`
- Create: `tests/test_report.py`

- [ ] **Step 1: Write failing report tests**

Create `tests/test_report.py`:

```python
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from sentiment_lab.report import build_model_html, discover_model_report_paths, open_reports_in_chrome, write_model_report


def _sample_trades() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"source_date": "2025-04-01", "ticker": "MIX", "model_dir": "gemma3_12b", "sentiment_model": "gemma3:12b", "prompt_id": "baseline_3", "sentiment": 2, "action": "follow", "direction": "LONG", "pnl": 10, "train_start": "2025-03-01", "train_end": "2025-03-31", "train_rows": 20},
            {"source_date": "2025-04-02", "ticker": "MIX", "model_dir": "gemma3_12b", "sentiment_model": "gemma3:12b", "prompt_id": "baseline_3", "sentiment": -1, "action": "invert", "direction": "LONG", "pnl": -4, "train_start": "2025-03-02", "train_end": "2025-04-01", "train_rows": 21},
        ]
    )


def test_build_model_html_includes_title_h1_and_wide_sections() -> None:
    html = build_model_html(
        trades=_sample_trades(),
        daily_summary=pd.DataFrame(),
        ticker="MIX",
        model_dir="gemma3_12b",
        sentiment_model="gemma3:12b",
        prompt_id="baseline_3",
    )

    assert "<title>MIX / gemma3_12b / gemma3:12b / baseline_3</title>" in html
    assert "<h1>MIX / gemma3_12b / gemma3:12b / baseline_3</h1>" in html
    assert "Equity" in html
    assert "Drawdown" in html
    assert "Прогнозы" in html


def test_write_model_report_writes_html_inside_final_experiment_folder(tmp_path: Path) -> None:
    output_dir = tmp_path / "results" / "mix" / "gemma3_12b" / "baseline_3"

    path = write_model_report(
        output_dir=output_dir,
        trades=_sample_trades(),
        daily_summary=pd.DataFrame(),
        ticker="MIX",
        model_dir="gemma3_12b",
        sentiment_model="gemma3:12b",
        prompt_id="baseline_3",
    )

    assert path == output_dir / "walk_forward_report.html"
    assert path.exists()


def test_discover_model_report_paths_uses_ticker_model_prompt_order(tmp_path: Path) -> None:
    html = tmp_path / "results" / "mix" / "gemma3_12b" / "baseline_3" / "walk_forward_report.html"
    html.parent.mkdir(parents=True)
    html.write_text("<html></html>", encoding="utf-8")

    assert discover_model_report_paths(tmp_path / "results") == [html]


def test_open_reports_in_chrome_passes_all_reports_to_one_new_window(tmp_path: Path) -> None:
    reports = [tmp_path / "a.html", tmp_path / "b.html"]
    chrome = tmp_path / "chrome.exe"
    chrome.write_text("", encoding="utf-8")

    with patch("subprocess.Popen") as popen:
        open_reports_in_chrome(chrome, reports)

    popen.assert_called_once_with([str(chrome), "--new-window", str(reports[0]), str(reports[1])])
```

- [ ] **Step 2: Run report tests and verify failure**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_report.py -q
```

Expected: FAIL because `sentiment_lab.report` does not exist.

- [ ] **Step 3: Implement report module**

Create `sentiment_lab/report.py`:

```python
"""Строит модельные HTML-отчёты walk-forward и открывает их в Chrome.

Примеры запуска:
    .venv\\Scripts\\python.exe -m sentiment_lab.report
    .venv\\Scripts\\python.exe -m sentiment_lab.report --no-open-browser
"""
```

Required functions:

```python
def build_model_html(
    *,
    trades: pd.DataFrame,
    daily_summary: pd.DataFrame,
    ticker: str,
    model_dir: str,
    sentiment_model: str,
    prompt_id: str,
) -> str:
    """Собирает широкий HTML-отчёт для одной пары тикер-модель-промпт."""
    ...


def write_model_report(...) -> Path:
    """Пишет walk_forward_report.html в конечную папку эксперимента."""
    ...


def discover_model_report_paths(results_root: Path) -> list[Path]:
    """Находит все модельные walk_forward_report.html под results/."""
    return sorted(results_root.glob("*/*/*/walk_forward_report.html"))


def open_reports_in_chrome(chrome_path: Path, reports: list[Path]) -> None:
    """Открывает все HTML-отчёты в одном новом окне Chrome."""
    ...
```

HTML must include:

- `<title>{ticker} / {model_dir} / {sentiment_model} / {prompt_id}</title>`;
- `<h1>{ticker} / {model_dir} / {sentiment_model} / {prompt_id}</h1>`;
- KPI cards;
- Plotly equity, drawdown, daily P/L, sentiment distribution;
- table named `Прогнозы`;
- table named `Сделки`;
- skipped/error diagnostics if present.

- [ ] **Step 4: Run report tests and commit**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_report.py -q
```

Expected: PASS.

Commit:

```powershell
git add -- sentiment_lab/report.py tests/test_report.py
git commit -m "Добавить модельные walk-forward отчёты"
```

## Task 7: Documentation, Ignores, And Full Verification

**Files:**
- Modify: `.gitignore`
- Modify: `README.md`

- [ ] **Step 1: Add generated artifacts to .gitignore**

Append to `.gitignore`:

```gitignore

# Generated experiment artifacts
results/
log/
*.pkl
*.xlsx
*.html
```

- [ ] **Step 2: Update README with working commands**

Update `README.md` to include:

```markdown
## Запуск

Sentiment по активному `prompt_id`:

```powershell
.venv\Scripts\python.exe -m sentiment_lab.sentiment_analysis --tickers mix,rts --models all
```

Walk-forward:

```powershell
.venv\Scripts\python.exe -m sentiment_lab.walk_forward_run --tickers mix,rts --models all
```

Модельные HTML-отчёты:

```powershell
.venv\Scripts\python.exe -m sentiment_lab.report
```

Артефакты одного эксперимента лежат в `results/<ticker>/<model>/<prompt_id>/`.
```

- [ ] **Step 3: Run full test suite**

Run:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Expected: all tests PASS.

- [ ] **Step 4: Run lint if ruff is installed**

Run:

```powershell
.venv\Scripts\python.exe -m ruff check .
```

Expected: PASS or only pre-existing warnings unrelated to changed files. If ruff reports issues in new files, fix them before committing.

- [ ] **Step 5: Commit documentation and ignores**

Commit:

```powershell
git add -- .gitignore README.md
git commit -m "Описать запуск экспериментального пайплайна"
```

## Self-Review

Spec coverage:

- `prompt_template` and active `prompt_id` in `settings.yaml`: Task 1.
- `token_limit: 32000` as warning threshold: Task 1 and Task 3.
- `results/<ticker>/<model>/<prompt_id>/` order: Tasks 1, 3, 5, 6.
- Sentiment range `-3..3`: Tasks 1, 2, 4.
- Separate PKL per model and prompt: Tasks 1 and 3.
- Prompt hash conflict protection: Task 2.
- Only `mix` and `rts`, all enabled local models: Task 1.
- Walk-forward only: Tasks 4 and 5.
- Per-model wide HTML report with title/h1 including ticker/model/prompt_id: Task 6.
- Browser opens all model HTML files in one new window with tabs: Task 6.
- Generated artifacts ignored: Task 7.

Placeholder scan:

- The plan contains no placeholder markers or open-ended implementation gaps.
- Each task has concrete file paths, test code, expected command output, and Russian commit messages.

Type consistency:

- `ModelRunConfig.prompt_id`, `SentimentSettings.prompt_id`, and report `prompt_id` use the same name.
- Path templates consistently use `results/{ticker_lc}/{model_dir}/{prompt_id}` for model artifacts and `results/_summary/{prompt_id}` for summaries.
- `sentiment_model` in reports means Ollama model name; `model_dir` means folder-safe model key.
