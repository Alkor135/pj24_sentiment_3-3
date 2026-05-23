"""Собирает sentiment-оценки новостей через локальные модели Ollama.

Примеры запуска:
    .venv\\Scripts\\python.exe -m sentiment_lab.sentiment_analysis
    .venv\\Scripts\\python.exe -m sentiment_lab.sentiment_analysis --tickers mix,rts --models all
    .venv\\Scripts\\python.exe -m sentiment_lab.sentiment_analysis --tickers mix,rts --models gemma3_12b,gemma4_e2b,gemma4_e4b,qwen2.5_7b,qwen2.5_14b,qwen3_14b
    .venv\\Scripts\\python.exe -m sentiment_lab.sentiment_analysis --tickers mix,rts --models gemma3_12b,gemma4_e2b,gemma4_e4b,qwen2.5_7b,qwen2.5_14b  AlfaM

Модуль содержит утилиты парсинга, защиту PKL от смешивания prompt_id,
расчёт sentiment по markdown-файлам и CLI массового запуска.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import pickle
import re
import sqlite3
import subprocess
from typing import Any, Callable

import pandas as pd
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


STRICT_NUMBER_REGEX = re.compile(r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*$")

app = typer.Typer(help="Собирает sentiment-оценки новостей через локальные модели Ollama.")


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


def find_md_files(md_dir: Path) -> list[Path]:
    """Возвращает markdown-файлы, отсортированные по имени."""

    return sorted(path for path in md_dir.rglob("*.md") if path.is_file())


def read_markdown(path: Path) -> str:
    """Читает markdown-файл как UTF-8 текст."""

    return path.read_text(encoding="utf-8", errors="replace").strip()


def compute_content_hash(path: Path) -> str:
    """Считает SHA-256 хэш содержимого файла."""

    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_date_from_path(path: Path) -> str | None:
    """Извлекает дату YYYY-MM-DD из пути markdown-файла."""

    match = re.search(r"(\d{4}-\d{2}-\d{2})", str(path))
    return match.group(1) if match else None


def get_token_count(text: str) -> int:
    """Оценивает количество токенов через cl100k_base."""

    return len(tiktoken.get_encoding("cl100k_base").encode(text))


def warn_if_token_limit_exceeded(prompt: str, token_limit: int, file_name: str) -> int:
    """Логирует предупреждение, если prompt превышает порог токенов."""

    prompt_tokens = get_token_count(prompt)
    if prompt_tokens > token_limit:
        logging.warning(
            "Prompt для %s содержит %s токенов, превышает порог %s.",
            file_name,
            prompt_tokens,
            token_limit,
        )
    return prompt_tokens


def parse_ollama_processor_status(ps_output: str, model: str) -> str:
    """Извлекает из `ollama ps` распределение модели между CPU и GPU."""

    for line in ps_output.splitlines():
        stripped = line.strip()
        if not stripped.startswith(model):
            continue

        mixed = re.search(r"(?P<cpu>\d+)%/(?P<gpu>\d+)%\s+CPU/GPU", stripped)
        if mixed:
            return f"CPU {mixed.group('cpu')}% / GPU {mixed.group('gpu')}%"

        gpu_only = re.search(r"(?P<gpu>\d+)%\s+GPU", stripped)
        if gpu_only:
            return f"CPU 0% / GPU {gpu_only.group('gpu')}%"

        cpu_only = re.search(r"(?P<cpu>\d+)%\s+CPU", stripped)
        if cpu_only:
            return f"CPU {cpu_only.group('cpu')}% / GPU 0%"

        return "модель загружена, распределение CPU/GPU не распознано"

    return "модель не отображается в ollama ps"


def get_ollama_processor_status(model: str) -> str:
    """Возвращает текущую загрузку модели в CPU/GPU по выводу `ollama ps`."""

    try:
        completed = subprocess.run(
            ["ollama", "ps"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
    except Exception as exc:
        return f"статус Ollama недоступен ({exc.__class__.__name__})"
    return parse_ollama_processor_status(completed.stdout, model)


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


def _parse_date(value: Any) -> Any:
    """Преобразует значение в date или None."""

    if value is None:
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date()


def attach_market_features(df: pd.DataFrame, quotes_path: Path | None) -> pd.DataFrame:
    """Добавляет body, next_body и next_open_to_open из дневной SQLite-БД котировок."""

    result = df.copy()
    if result.empty:
        for column in ("body", "next_body", "next_open_to_open"):
            if column not in result.columns:
                result[column] = None
        return result
    if quotes_path is None or not quotes_path.exists():
        result["body"] = None
        result["next_body"] = None
        result["next_open_to_open"] = None
        return result

    with sqlite3.connect(str(quotes_path)) as conn:
        quotes = pd.read_sql_query(
            "SELECT TRADEDATE, OPEN, CLOSE FROM Futures",
            conn,
            parse_dates=["TRADEDATE"],
        )

    quotes = quotes.dropna(subset=["TRADEDATE", "OPEN", "CLOSE"]).sort_values("TRADEDATE").reset_index(drop=True)
    quotes["date_only"] = quotes["TRADEDATE"].dt.date
    quotes["body_value"] = quotes["CLOSE"] - quotes["OPEN"]
    bodies = dict(zip(quotes["date_only"], quotes["body_value"], strict=True))
    dates = list(quotes["date_only"])
    opens = list(quotes["OPEN"])

    def next_index(date_value: Any) -> int | None:
        """Возвращает индекс первой котировки после заданной даты."""

        parsed = _parse_date(date_value)
        if parsed is None:
            return None
        for index, quote_date in enumerate(dates):
            if quote_date > parsed:
                return index
        return None

    def next_body(date_value: Any) -> float | None:
        """Возвращает тело следующей свечи."""

        index = next_index(date_value)
        if index is None:
            return None
        return float(quotes.iloc[index]["body_value"])

    def next_open_to_open(date_value: Any) -> float | None:
        """Возвращает изменение открытия следующей свечи к последующей."""

        index = next_index(date_value)
        if index is None or index + 1 >= len(opens):
            return None
        return float(opens[index + 1] - opens[index])

    result["_date"] = result["source_date"].apply(_parse_date)
    result["body"] = result["_date"].map(bodies)
    result["next_body"] = result["source_date"].apply(next_body)
    result["next_open_to_open"] = result["source_date"].apply(next_open_to_open)
    return result.drop(columns=["_date"])


def save_results(path: Path, df: pd.DataFrame) -> None:
    """Сохраняет итоговый DataFrame результатов в PKL-файл."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file_obj:
        pickle.dump(df, file_obj)


def processed_at_utc() -> datetime:
    """Возвращает текущее UTC-время обработки."""

    return datetime.now(timezone.utc)


def _score_one_file(
    *,
    md_file: Path,
    config: ModelRunConfig,
    sentiment_settings: SentimentSettings,
    active_prompt_hash: str,
    run_ollama_func: Callable[..., str],
    processor_status_func: Callable[[str], str],
    console_func: Callable[[str], None],
) -> dict[str, Any]:
    """Считает sentiment и метаданные для одного markdown-файла."""

    news_text = read_markdown(md_file)
    prompt = build_prompt(
        sentiment_settings.prompt_template,
        ticker=config.ticker,
        ticker_lc=config.ticker_lc,
        model_dir=config.model_dir,
        ollama_model=config.ollama_model,
        news_text=news_text,
    )
    processor_status = processor_status_func(config.ollama_model)
    console_func(
        "[MODEL] "
        f"{config.ticker}/{config.model_dir}/{config.prompt_id} {md_file.name}: "
        f"{config.ollama_model} -> {processor_status}"
    )
    raw_response = ""
    sentiment: int | None = None
    for attempt in range(sentiment_settings.max_retry_passes + 1):
        raw_response = run_ollama_func(
            model=config.ollama_model,
            prompt=prompt,
            keep_alive=sentiment_settings.keep_alive,
            timeout=sentiment_settings.ollama_timeout_seconds,
        )
        sentiment = parse_sentiment_strict(
            raw_response,
            scale_min=sentiment_settings.scale_min,
            scale_max=sentiment_settings.scale_max,
        )
        if sentiment is not None:
            break
        if attempt < sentiment_settings.max_retry_passes:
            logging.warning("Повторный запрос для %s из-за ответа %r.", md_file.name, raw_response)

    return {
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
        "prompt_tokens": warn_if_token_limit_exceeded(
            prompt,
            sentiment_settings.token_limit,
            md_file.name,
        ),
        "raw_response": raw_response,
        "sentiment": sentiment,
        "processed_at": processed_at_utc(),
    }


def process_markdown_files(
    *,
    config: ModelRunConfig,
    sentiment_settings: SentimentSettings,
    markdown_dir: Path,
    quote_db_path: Path | None,
    run_ollama_func: Callable[..., str] = run_ollama,
    processor_status_func: Callable[[str], str] = get_ollama_processor_status,
    console_func: Callable[[str], None] = typer.echo,
    show_progress: bool = True,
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

    files = find_md_files(markdown_dir)
    progress = (
        tqdm(files, desc=f"{config.ticker}/{config.model_dir}/{config.prompt_id}", unit="file")
        if show_progress
        else files
    )
    processed_since_checkpoint = 0
    processed_total = 0
    for md_file in progress:
        if sentiment_settings.use_cache and not should_process_file(md_file, existing_df):
            continue
        rows_by_path[str(md_file.resolve())] = _score_one_file(
            md_file=md_file,
            config=config,
            sentiment_settings=sentiment_settings,
            active_prompt_hash=active_prompt_hash,
            run_ollama_func=run_ollama_func,
            processor_status_func=processor_status_func,
            console_func=console_func,
        )
        processed_since_checkpoint += 1
        processed_total += 1

        if sentiment_settings.save_every > 0 and processed_since_checkpoint >= sentiment_settings.save_every:
            checkpoint = pd.DataFrame(rows_by_path.values())
            save_results(config.sentiment_pkl, checkpoint)
            console_func(
                "[CHECKPOINT] "
                f"{config.ticker}/{config.model_dir}/{config.prompt_id}: "
                f"{processed_total} обработано в текущем запуске, "
                f"всего строк {len(checkpoint)} -> {config.sentiment_pkl}"
            )
            processed_since_checkpoint = 0

    df = pd.DataFrame(rows_by_path.values())
    if not df.empty and "source_date" in df.columns:
        df = (
            df.sort_values(["source_date", "processed_at"], kind="stable")
            .drop_duplicates("source_date", keep="last")
            .reset_index(drop=True)
        )
    df = attach_market_features(df, quote_db_path)
    save_results(config.sentiment_pkl, df)
    console_func(
        "[SAVE] "
        f"{config.ticker}/{config.model_dir}/{config.prompt_id}: "
        f"финальное сохранение {len(df)} строк -> {config.sentiment_pkl}"
    )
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
    configs = build_model_run_configs(
        settings,
        tickers=_parse_csv(tickers),
        models=_parse_csv(models),
        root=root,
    )
    for config in configs:
        markdown_dir = Path(str(settings.data["markdown_root"]))
        quote_db = Path(str(settings.data["quote_db_template"]).format(ticker=config.ticker))
        df = process_markdown_files(
            config=config,
            sentiment_settings=settings.sentiment,
            markdown_dir=markdown_dir,
            quote_db_path=quote_db,
        )
        typer.echo(f"[OK] {config.ticker}/{config.model_dir}/{config.prompt_id}: {len(df)} строк")


if __name__ == "__main__":
    app()
