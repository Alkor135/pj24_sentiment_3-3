"""Запускает дневной walk-forward бэктест по готовым sentiment_scores.pkl.

Примеры запуска:
    .venv\\Scripts\\python.exe -m sentiment_lab.walk_forward_run
    .venv\\Scripts\\python.exe -m sentiment_lab.walk_forward_run --tickers rts --models gemma3_12b
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path
import pickle
from typing import Any

import pandas as pd
import typer

from sentiment_lab.config import (
    ModelRunConfig,
    SentimentSettings,
    WalkForwardSettings,
    build_model_run_configs,
    load_project_settings,
)
from sentiment_lab.walk_forward_core import (
    run_walk_forward_model,
    save_global_summary,
    save_model_outputs,
)


app = typer.Typer(help="Запустить дневной walk-forward по готовым sentiment_scores.pkl.")


def parse_date(value: Any) -> date:
    """Преобразует YAML/CLI значение даты в datetime.date."""

    if isinstance(value, date):
        return value
    parsed = pd.to_datetime(str(value), errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"Некорректная дата: {value!r}")
    return parsed.date()


def parse_csv(value: str | None) -> list[str] | None:
    """Разбирает CLI-строку через запятую."""

    if value is None or value.strip() == "":
        return None
    if value.strip() == "all":
        return ["all"]
    return [item.strip() for item in value.split(",") if item.strip()]


def load_sentiment(path: Path) -> pd.DataFrame:
    """Загружает sentiment PKL и нормализует source_date, sentiment, next_body."""

    if not path.exists():
        raise FileNotFoundError(f"Файл sentiment PKL не найден: {path}")
    with path.open("rb") as file_obj:
        data = pickle.load(file_obj)

    df = pd.DataFrame(data)
    required = {"source_date", "sentiment", "next_body"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"PKL не содержит обязательные колонки: {sorted(missing)}. "
            "Запусти sentiment-анализ, чтобы дополнить pkl колонками для walk-forward."
        )

    df["source_date"] = pd.to_datetime(df["source_date"], errors="coerce").dt.date
    df["sentiment"] = pd.to_numeric(df["sentiment"], errors="coerce")
    df["next_body"] = pd.to_numeric(df["next_body"], errors="coerce")
    return df.dropna(subset=["source_date", "sentiment", "next_body"])


def index_by_date(df: pd.DataFrame) -> pd.DataFrame:
    """Проверяет уникальность дат и делает source_date индексом."""

    if df["source_date"].duplicated().any():
        duplicates = df.loc[df["source_date"].duplicated(keep=False), "source_date"].unique()
        raise ValueError(f"В pkl несколько строк за одну дату: {sorted(duplicates)[:5]}")
    indexed = df.set_index("source_date")[["sentiment", "next_body"]].sort_index()
    indexed["sentiment"] = indexed["sentiment"].astype(int)
    return indexed


def load_sentiment_pkl(path: Path) -> pd.DataFrame:
    """Загружает sentiment PKL и возвращает индексированный по датам DataFrame."""

    return index_by_date(load_sentiment(path))


def run_one_model(
    *,
    config: ModelRunConfig,
    sentiment_settings: SentimentSettings,
    walk_forward_settings: WalkForwardSettings,
) -> dict[str, Any]:
    """Запускает WF для одной модели и пишет результаты в конечную папку эксперимента."""

    result = run_walk_forward_model(
        indexed=load_sentiment_pkl(config.sentiment_pkl),
        ticker=config.ticker,
        model_dir=config.model_dir,
        sentiment_model=config.ollama_model,
        prompt_id=config.prompt_id,
        quantity=config.quantity_test,
        start_date=parse_date(walk_forward_settings.backtest_start_date),
        end_date=parse_date(walk_forward_settings.backtest_end_date)
        if walk_forward_settings.backtest_end_date
        else None,
        train_months=walk_forward_settings.train_months,
        min_train_rows=walk_forward_settings.min_train_rows,
        scale_min=sentiment_settings.scale_min,
        scale_max=sentiment_settings.scale_max,
    )
    save_model_outputs(
        output_dir=config.model_output_dir,
        ticker=config.ticker,
        sentiment_model=config.ollama_model,
        prompt_id=config.prompt_id,
        daily_summaries=result.daily_summaries,
        trades=result.trades,
        model_summary=result.model_summary,
        save_daily_artifacts=walk_forward_settings.save_daily_artifacts,
        daily_artifacts=result.daily_artifacts,
    )
    return result.model_summary


def error_summary(config: ModelRunConfig, error: Exception) -> dict[str, Any]:
    """Формирует summary-строку об ошибке запуска модели."""

    return {
        "ticker": config.ticker,
        "model_dir": config.model_dir,
        "sentiment_model": config.ollama_model,
        "prompt_id": config.prompt_id,
        "status": "error",
        "days": 0,
        "ok_days": 0,
        "skipped_days": 0,
        "error_days": 1,
        "trades": 0,
        "total_pnl": 0.0,
        "winrate": 0.0,
        "max_drawdown": 0.0,
        "error": str(error),
    }


def summary_dir(root: Path, template: str, prompt_id: str) -> Path:
    """Строит путь к общей папке summary для prompt_id."""

    return root / template.format(prompt_id=prompt_id)


@app.command()
def main(
    tickers: str | None = typer.Option(None, "--tickers", help="Тикеры через запятую."),
    models: str | None = typer.Option(None, "--models", help="Модели через запятую или all."),
    start_date: str | None = typer.Option(None, "--start-date", help="Дата начала YYYY-MM-DD."),
    end_date: str | None = typer.Option(None, "--end-date", help="Дата окончания YYYY-MM-DD."),
    train_months: int | None = typer.Option(None, "--train-months", help="Количество месяцев обучения."),
    settings_path: Path = typer.Option(Path("settings.yaml"), "--settings", help="Путь к settings.yaml."),
) -> None:
    """Точка входа CLI: запускает walk-forward по выбранным тикерам и моделям."""

    settings = load_project_settings(settings_path)
    walk_forward = settings.walk_forward
    if start_date is not None:
        walk_forward = replace(walk_forward, backtest_start_date=start_date)
    if end_date is not None:
        walk_forward = replace(walk_forward, backtest_end_date=end_date)
    if train_months is not None:
        walk_forward = replace(walk_forward, train_months=train_months)

    root = settings_path.resolve().parent
    summaries: list[dict[str, Any]] = []
    configs = build_model_run_configs(settings, tickers=parse_csv(tickers), models=parse_csv(models), root=root)
    for config in configs:
        try:
            summaries.append(
                run_one_model(
                    config=config,
                    sentiment_settings=settings.sentiment,
                    walk_forward_settings=walk_forward,
                )
            )
        except Exception as exc:
            summaries.append(error_summary(config, exc))
            if not walk_forward.keep_going:
                raise
            typer.echo(f"[ERROR] {config.ticker}/{config.model_dir}/{config.prompt_id}: {exc}")

    target = summary_dir(root, walk_forward.summary_dir_template, settings.sentiment.prompt_id)
    save_global_summary(target, summaries)
    typer.echo(f"Готово: {len(summaries)} summary строк -> {target}")


if __name__ == "__main__":
    app()
