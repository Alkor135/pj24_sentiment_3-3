"""Ядро дневного walk-forward бэктеста.

Примеры запуска связанных тестов:
    .venv\\Scripts\\python.exe -m pytest tests/test_walk_forward_core.py -q
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import json
from pathlib import Path
from typing import Any

import pandas as pd


VALID_ACTIONS = {"follow", "invert", "skip"}


@dataclass
class WalkForwardDayResult:
    """Хранит результат одного тестового дня walk-forward."""

    summary: dict[str, Any]
    trade: dict[str, Any] | None
    grouped: pd.DataFrame | None
    rules: list[dict[str, Any]] | None


@dataclass
class WalkForwardModelResult:
    """Хранит итог полного walk-forward прогона одной модели."""

    daily_summaries: list[dict[str, Any]]
    trades: pd.DataFrame
    model_summary: dict[str, Any]
    daily_artifacts: dict[date, WalkForwardDayResult]


def sentiment_values(scale_min: int, scale_max: int) -> list[int]:
    """Возвращает полный список sentiment-значений для заданной шкалы."""

    if scale_min > scale_max:
        raise ValueError("scale_min должен быть меньше или равен scale_max")
    return list(range(scale_min, scale_max + 1))


def training_window_for(test_date: date, train_months: int) -> tuple[date, date]:
    """Возвращает границы обучающего окна для заданного тестового дня."""

    if train_months < 1:
        raise ValueError("train_months должен быть >= 1")
    start = (pd.Timestamp(test_date) - pd.DateOffset(months=train_months)).date()
    end = test_date - timedelta(days=1)
    return start, end


def split_walk_forward_day(
    indexed: pd.DataFrame,
    *,
    test_date: date,
    train_months: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Разделяет индексированный DataFrame на обучение и один тестовый день."""

    train_start, train_end = training_window_for(test_date, train_months)
    train_mask = (indexed.index >= train_start) & (indexed.index <= train_end)
    test_mask = indexed.index == test_date
    return indexed.loc[train_mask].copy(), indexed.loc[test_mask].copy()


def iter_test_dates(
    indexed: pd.DataFrame,
    *,
    start_date: date,
    end_date: date | None,
) -> list[date]:
    """Возвращает доступные тестовые даты внутри заданного диапазона."""

    if indexed.empty:
        return []
    last_date = max(indexed.index)
    effective_end = end_date or last_date
    return [source_date for source_date in indexed.index if start_date <= source_date <= effective_end]


def build_follow_trades(aggregated: pd.DataFrame, quantity: int) -> pd.DataFrame:
    """Строит обучающие follow-сделки для оценки каждого sentiment."""

    rows: list[dict[str, Any]] = []
    for source_date, row in aggregated.iterrows():
        sentiment = int(row["sentiment"])
        next_body = float(row["next_body"])
        direction = "LONG" if sentiment >= 0 else "SHORT"
        pnl = next_body * quantity if direction == "LONG" else -next_body * quantity
        rows.append(
            {
                "source_date": source_date,
                "sentiment": sentiment,
                "direction": direction,
                "next_body": next_body,
                "pnl": pnl,
            }
        )
    return pd.DataFrame(rows)


def group_by_sentiment(trades: pd.DataFrame, *, scale_min: int, scale_max: int) -> pd.DataFrame:
    """Группирует обучающие сделки по полному диапазону sentiment."""

    full = pd.DataFrame({"sentiment": sentiment_values(scale_min, scale_max)})
    if trades.empty:
        full["count_pos"] = 0
        full["count_neg"] = 0
        full["total_pnl"] = 0.0
        full["trades"] = 0
        return full

    normalized = trades.copy()
    normalized["sentiment"] = normalized["sentiment"].astype(int)
    grouped = (
        normalized.groupby("sentiment")
        .agg(
            count_pos=("pnl", lambda s: int((s > 0).sum())),
            count_neg=("pnl", lambda s: int((s < 0).sum())),
            total_pnl=("pnl", "sum"),
            trades=("pnl", "size"),
        )
        .reset_index()
    )
    result = full.merge(grouped, on="sentiment", how="left").fillna(
        {"count_pos": 0, "count_neg": 0, "total_pnl": 0.0, "trades": 0}
    )
    for column in ("count_pos", "count_neg", "trades"):
        result[column] = result[column].astype(int)
    return result.sort_values("sentiment").reset_index(drop=True)


def _action_from_total_pnl(total_pnl: float) -> str:
    """Преобразует знак total_pnl в действие follow или invert."""

    return "follow" if total_pnl > 0 else "invert"


def recommend_action(total_pnl_by_sentiment: pd.Series, sentiment: int, *, scale_min: int, scale_max: int) -> str:
    """Выбирает действие для sentiment, включая fallback для нулевого P/L."""

    total_pnl = float(total_pnl_by_sentiment.loc[sentiment])
    if total_pnl > 0:
        return "follow"
    if total_pnl < 0:
        return "invert"

    values = sentiment_values(scale_min, scale_max)
    for distance in range(1, len(values)):
        left_sentiment = sentiment - distance
        right_sentiment = sentiment + distance
        left_value = None
        right_value = None

        if left_sentiment in total_pnl_by_sentiment.index:
            candidate = float(total_pnl_by_sentiment.loc[left_sentiment])
            if candidate != 0:
                left_value = candidate
        if right_sentiment in total_pnl_by_sentiment.index:
            candidate = float(total_pnl_by_sentiment.loc[right_sentiment])
            if candidate != 0:
                right_value = candidate

        if left_value is None and right_value is None:
            continue
        if left_value is None:
            return _action_from_total_pnl(right_value)
        if right_value is None:
            return _action_from_total_pnl(left_value)
        if abs(left_value) > abs(right_value):
            return _action_from_total_pnl(left_value)
        if abs(right_value) > abs(left_value):
            return _action_from_total_pnl(right_value)

    raise ValueError("Невозможно определить рекомендацию: все значения total_pnl равны 0.")


def build_rules_recommendation(
    grouped: pd.DataFrame,
    *,
    scale_min: int,
    scale_max: int,
) -> list[dict[str, int | str]]:
    """Создаёт правила follow/invert для всех sentiment в заданной шкале."""

    normalized = grouped.copy()
    normalized["sentiment"] = normalized["sentiment"].astype(int)
    total_pnl = normalized.set_index("sentiment")["total_pnl"]
    return [
        {
            "min": sentiment,
            "max": sentiment,
            "action": recommend_action(total_pnl, sentiment, scale_min=scale_min, scale_max=scale_max),
        }
        for sentiment in sentiment_values(scale_min, scale_max)
    ]


def match_action(sentiment: float, rules: list[dict[str, Any]]) -> str:
    """Находит action из списка правил для конкретного sentiment."""

    for rule in rules:
        if float(rule["min"]) <= sentiment <= float(rule["max"]):
            action = str(rule["action"])
            if action not in VALID_ACTIONS:
                raise ValueError(f"Некорректное action в rules: {action}")
            return action
    return "skip"


def direction_for_action(sentiment: float, action: str) -> str:
    """Преобразует sentiment и action в направление LONG или SHORT."""

    if action == "follow":
        return "LONG" if sentiment >= 0 else "SHORT"
    return "SHORT" if sentiment >= 0 else "LONG"


def build_backtest(
    aggregated: pd.DataFrame,
    quantity: int,
    rules: list[dict[str, Any]],
) -> pd.DataFrame:
    """Применяет правила к тестовой выборке и возвращает сделки бэктеста."""

    rows: list[dict[str, Any]] = []
    for source_date, row in aggregated.iterrows():
        sentiment = int(row["sentiment"])
        next_body = float(row["next_body"])
        action = match_action(sentiment, rules)
        if action == "skip":
            continue
        direction = direction_for_action(sentiment, action)
        pnl = next_body * quantity if direction == "LONG" else -next_body * quantity
        rows.append(
            {
                "source_date": source_date,
                "sentiment": sentiment,
                "action": action,
                "direction": direction,
                "next_body": next_body,
                "quantity": quantity,
                "pnl": pnl,
            }
        )

    if not rows:
        return pd.DataFrame()
    result = pd.DataFrame(rows).sort_values("source_date").reset_index(drop=True)
    result["cum_pnl"] = result["pnl"].cumsum()
    return result


def render_rules_yaml(
    rules: list[dict[str, Any]],
    *,
    ticker: str,
    sentiment_model: str,
    prompt_id: str,
    test_date: date,
    train_start: date,
    train_end: date,
) -> str:
    """Рендерит дневные правила в YAML-текст для optional daily artifacts."""

    lines = [
        (
            f"rules:  # WF {ticker} {sentiment_model} prompt_id={prompt_id} "
            f"test_date={test_date} train={train_start}..{train_end}"
        )
    ]
    for rule in rules:
        lines.append(f"  - {{min: {rule['min']}, max: {rule['max']}, action: {rule['action']}}}")
    return "\n".join(lines) + "\n"


def _base_summary(
    *,
    ticker: str,
    model_dir: str,
    sentiment_model: str,
    prompt_id: str,
    test_date: date,
    train_start: date,
    train_end: date,
    train_rows: int,
    test_rows: int,
) -> dict[str, Any]:
    """Создаёт базовую строку summary для одного тестового дня."""

    return {
        "ticker": ticker,
        "model_dir": model_dir,
        "sentiment_model": sentiment_model,
        "prompt_id": prompt_id,
        "source_date": test_date,
        "train_start": train_start,
        "train_end": train_end,
        "train_rows": int(train_rows),
        "test_rows": int(test_rows),
        "status": "",
        "skip_reason": "",
        "error": "",
        "trades": 0,
        "pnl": 0.0,
    }


def run_walk_forward_day(
    *,
    indexed: pd.DataFrame,
    ticker: str,
    model_dir: str,
    sentiment_model: str,
    prompt_id: str,
    quantity: int,
    test_date: date,
    train_months: int,
    min_train_rows: int,
    scale_min: int,
    scale_max: int,
) -> WalkForwardDayResult:
    """Полностью рассчитывает один walk-forward день для одной модели и prompt_id."""

    train_start, train_end = training_window_for(test_date, train_months)
    train, test = split_walk_forward_day(indexed, test_date=test_date, train_months=train_months)
    summary = _base_summary(
        ticker=ticker,
        model_dir=model_dir,
        sentiment_model=sentiment_model,
        prompt_id=prompt_id,
        test_date=test_date,
        train_start=train_start,
        train_end=train_end,
        train_rows=len(train),
        test_rows=len(test),
    )

    if test.empty:
        summary["status"] = "skipped"
        summary["skip_reason"] = "no_test_row"
        return WalkForwardDayResult(summary, None, None, None)

    if len(train) < min_train_rows:
        summary["status"] = "skipped"
        summary["skip_reason"] = "insufficient_train_rows"
        return WalkForwardDayResult(summary, None, None, None)

    try:
        grouped = group_by_sentiment(build_follow_trades(train, quantity), scale_min=scale_min, scale_max=scale_max)
        rules = build_rules_recommendation(grouped, scale_min=scale_min, scale_max=scale_max)
        result = build_backtest(test, quantity, rules)
    except Exception as exc:
        summary["status"] = "skipped"
        summary["skip_reason"] = "rules_unavailable"
        summary["error"] = str(exc)
        return WalkForwardDayResult(summary, None, None, None)

    if result.empty:
        summary["status"] = "skipped"
        summary["skip_reason"] = "no_trade"
        return WalkForwardDayResult(summary, None, grouped, rules)

    trade = result.iloc[0].to_dict()
    summary["status"] = "ok"
    summary["trades"] = 1
    summary["pnl"] = float(trade["pnl"])
    return WalkForwardDayResult(summary, trade, grouped, rules)


def summarize_model(
    *,
    ticker: str,
    model_dir: str,
    sentiment_model: str,
    prompt_id: str,
    daily_summaries: list[dict[str, Any]],
    trades: pd.DataFrame,
) -> dict[str, Any]:
    """Считает итоговые метрики по всем дням одной модели."""

    ok_days = sum(1 for row in daily_summaries if row["status"] == "ok")
    skipped_days = sum(1 for row in daily_summaries if row["status"] == "skipped")
    error_days = sum(1 for row in daily_summaries if row["status"] == "error")
    total_pnl = float(trades["pnl"].sum()) if not trades.empty else 0.0
    winrate = float((trades["pnl"] > 0).mean() * 100) if not trades.empty else 0.0
    max_drawdown = 0.0
    if not trades.empty:
        cum = trades["pnl"].cumsum()
        max_drawdown = float((cum - cum.cummax()).min())
    status = "ok" if error_days == 0 else "error"
    return {
        "ticker": ticker,
        "model_dir": model_dir,
        "sentiment_model": sentiment_model,
        "prompt_id": prompt_id,
        "status": status,
        "days": len(daily_summaries),
        "ok_days": ok_days,
        "skipped_days": skipped_days,
        "error_days": error_days,
        "trades": int(len(trades)),
        "total_pnl": total_pnl,
        "winrate": winrate,
        "max_drawdown": max_drawdown,
    }


def run_walk_forward_model(
    *,
    indexed: pd.DataFrame,
    ticker: str,
    model_dir: str,
    sentiment_model: str,
    prompt_id: str,
    quantity: int,
    start_date: date,
    end_date: date | None,
    train_months: int,
    min_train_rows: int,
    scale_min: int,
    scale_max: int,
) -> WalkForwardModelResult:
    """Запускает walk-forward цикл по всем тестовым датам одной модели."""

    daily_summaries: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    daily_artifacts: dict[date, WalkForwardDayResult] = {}

    for test_date in iter_test_dates(indexed, start_date=start_date, end_date=end_date):
        day = run_walk_forward_day(
            indexed=indexed,
            ticker=ticker,
            model_dir=model_dir,
            sentiment_model=sentiment_model,
            prompt_id=prompt_id,
            quantity=quantity,
            test_date=test_date,
            train_months=train_months,
            min_train_rows=min_train_rows,
            scale_min=scale_min,
            scale_max=scale_max,
        )
        daily_summaries.append(day.summary)
        daily_artifacts[test_date] = day
        if day.trade is not None:
            row = dict(day.trade)
            row["ticker"] = ticker
            row["model_dir"] = model_dir
            row["sentiment_model"] = sentiment_model
            row["prompt_id"] = prompt_id
            row["train_start"] = day.summary["train_start"]
            row["train_end"] = day.summary["train_end"]
            row["train_rows"] = day.summary["train_rows"]
            trade_rows.append(row)

    trades = pd.DataFrame(trade_rows)
    if not trades.empty:
        trades = trades.sort_values("source_date").reset_index(drop=True)
        trades["cum_pnl"] = trades["pnl"].cumsum()

    model_summary = summarize_model(
        ticker=ticker,
        model_dir=model_dir,
        sentiment_model=sentiment_model,
        prompt_id=prompt_id,
        daily_summaries=daily_summaries,
        trades=trades,
    )
    return WalkForwardModelResult(daily_summaries, trades, model_summary, daily_artifacts)


def _json_default(value: Any) -> str:
    """Преобразует нестандартные типы в строки при записи JSON."""

    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def save_model_outputs(
    *,
    output_dir: Path,
    ticker: str,
    sentiment_model: str,
    prompt_id: str,
    daily_summaries: list[dict[str, Any]],
    trades: pd.DataFrame,
    model_summary: dict[str, Any],
    save_daily_artifacts: bool,
    daily_artifacts: dict[date, WalkForwardDayResult],
) -> None:
    """Сохраняет CSV/XLSX/JSON артефакты результата одной модели."""

    output_dir.mkdir(parents=True, exist_ok=True)
    trades.to_csv(output_dir / "trades.csv", index=False, encoding="utf-8-sig")
    trades.to_excel(output_dir / "trades.xlsx", index=False)
    pd.DataFrame(daily_summaries).to_csv(output_dir / "daily_summary.csv", index=False, encoding="utf-8-sig")
    (output_dir / "summary.json").write_text(
        json.dumps(model_summary, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )

    if save_daily_artifacts:
        for test_date, day in daily_artifacts.items():
            if day.grouped is None or day.rules is None:
                continue
            daily_dir = output_dir / "daily" / test_date.isoformat()
            daily_dir.mkdir(parents=True, exist_ok=True)
            day.grouped.to_excel(daily_dir / "group_stats.xlsx", index=False)
            (daily_dir / "rules.yaml").write_text(
                render_rules_yaml(
                    day.rules,
                    ticker=ticker,
                    sentiment_model=sentiment_model,
                    prompt_id=prompt_id,
                    test_date=test_date,
                    train_start=day.summary["train_start"],
                    train_end=day.summary["train_end"],
                ),
                encoding="utf-8",
            )


def save_global_summary(output_dir: Path, summaries: list[dict[str, Any]]) -> None:
    """Сохраняет общий summary.csv и summary.xlsx по всем моделям запуска."""

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(output_dir / "summary.csv", index=False, encoding="utf-8-sig")
    summary_df.to_excel(output_dir / "summary.xlsx", index=False)
    summary_df.to_excel(output_dir / "walk_forward_summary.xlsx", index=False)
