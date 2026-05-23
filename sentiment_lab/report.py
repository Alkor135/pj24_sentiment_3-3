"""Строит модельные HTML-отчёты walk-forward и открывает их в Chrome.

Примеры запуска:
    .venv\\Scripts\\python.exe -m sentiment_lab.report
    .venv\\Scripts\\python.exe -m sentiment_lab.report --no-open-browser
"""

from __future__ import annotations

from html import escape
import json
from pathlib import Path
import subprocess
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import typer

from sentiment_lab.config import build_model_run_configs, load_project_settings


DEFAULT_CHROME_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
app = typer.Typer(help="Собрать модельные HTML-отчёты walk-forward.")


def normalize_trades(trades: pd.DataFrame) -> pd.DataFrame:
    """Приводит trades DataFrame к ожидаемым колонкам и типам."""

    result = trades.copy()
    for column in (
        "source_date",
        "ticker",
        "model_dir",
        "sentiment_model",
        "prompt_id",
        "sentiment",
        "action",
        "direction",
        "pnl",
        "train_start",
        "train_end",
        "train_rows",
    ):
        if column not in result.columns:
            result[column] = ""
    result["source_date"] = pd.to_datetime(result["source_date"], errors="coerce")
    result["pnl"] = pd.to_numeric(result["pnl"], errors="coerce").fillna(0.0)
    result["sentiment"] = pd.to_numeric(result["sentiment"], errors="coerce")
    return result.sort_values("source_date").reset_index(drop=True)


def normalize_daily_summary(daily_summary: pd.DataFrame) -> pd.DataFrame:
    """Приводит daily_summary DataFrame к ожидаемым колонкам и типам."""

    result = daily_summary.copy()
    for column in ("source_date", "status", "skip_reason", "error", "pnl"):
        if column not in result.columns:
            result[column] = ""
    result["source_date"] = pd.to_datetime(result["source_date"], errors="coerce")
    result["pnl"] = pd.to_numeric(result["pnl"], errors="coerce").fillna(0.0)
    return result.sort_values("source_date").reset_index(drop=True)


def _daily_pnl(trades: pd.DataFrame) -> pd.Series:
    """Возвращает дневной P/L по сделкам."""

    if trades.empty:
        return pd.Series(dtype=float)
    return trades.groupby(trades["source_date"].dt.date)["pnl"].sum().sort_index()


def _max_drawdown(daily_pnl: pd.Series) -> float:
    """Считает максимальную просадку по дневному P/L."""

    if daily_pnl.empty:
        return 0.0
    equity = daily_pnl.cumsum()
    return float((equity - equity.cummax()).min())


def _profit_factor(trades: pd.DataFrame) -> float:
    """Считает profit factor по сделкам."""

    if trades.empty:
        return 0.0
    gross_profit = float(trades.loc[trades["pnl"] > 0, "pnl"].sum())
    gross_loss = abs(float(trades.loc[trades["pnl"] < 0, "pnl"].sum()))
    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def _kpi_values(trades: pd.DataFrame, daily_summary: pd.DataFrame) -> dict[str, Any]:
    """Считает KPI для модельного HTML-отчёта."""

    daily_pnl = _daily_pnl(trades)
    total_pnl = float(trades["pnl"].sum()) if not trades.empty else 0.0
    max_drawdown = _max_drawdown(daily_pnl)
    return {
        "total P/L": total_pnl,
        "trades": int(len(trades)),
        "winrate": float((trades["pnl"] > 0).mean() * 100) if not trades.empty else 0.0,
        "profit factor": _profit_factor(trades),
        "max drawdown": max_drawdown,
        "recovery factor": total_pnl / abs(max_drawdown) if max_drawdown else 0.0,
        "avg trade": total_pnl / len(trades) if not trades.empty else 0.0,
        "best day": float(daily_pnl.max()) if not daily_pnl.empty else 0.0,
        "worst day": float(daily_pnl.min()) if not daily_pnl.empty else 0.0,
        "skipped days": int((daily_summary["status"] == "skipped").sum()) if not daily_summary.empty else 0,
    }


def _format_value(value: Any) -> str:
    """Форматирует KPI-значение для HTML."""

    if isinstance(value, float):
        if value == float("inf"):
            return "inf"
        return f"{value:,.2f}"
    return str(value)


def _kpi_html(kpis: dict[str, Any]) -> str:
    """Рендерит KPI-блок."""

    cards = []
    for name, value in kpis.items():
        cards.append(
            "<div class=\"kpi\">"
            f"<div class=\"kpi-name\">{escape(name)}</div>"
            f"<div class=\"kpi-value\">{escape(_format_value(value))}</div>"
            "</div>"
        )
    return "<section class=\"kpis\">" + "\n".join(cards) + "</section>"


def _figure_html(fig: go.Figure, *, include_plotlyjs: bool) -> str:
    """Преобразует Plotly figure в HTML-фрагмент."""

    return pio.to_html(fig, include_plotlyjs=include_plotlyjs, full_html=False, config={"responsive": True})


def _equity_figure(trades: pd.DataFrame) -> go.Figure:
    """Создаёт график Equity."""

    daily_pnl = _daily_pnl(trades)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(daily_pnl.index), y=daily_pnl.cumsum(), mode="lines+markers", name="Equity"))
    fig.update_layout(title="Equity", height=360, margin={"l": 40, "r": 24, "t": 56, "b": 40})
    return fig


def _drawdown_figure(trades: pd.DataFrame) -> go.Figure:
    """Создаёт график Drawdown."""

    daily_pnl = _daily_pnl(trades)
    equity = daily_pnl.cumsum()
    drawdown = equity - equity.cummax() if not equity.empty else pd.Series(dtype=float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(drawdown.index), y=drawdown, mode="lines", fill="tozeroy", name="Drawdown"))
    fig.update_layout(title="Drawdown", height=340, margin={"l": 40, "r": 24, "t": 56, "b": 40})
    return fig


def _daily_pnl_figure(trades: pd.DataFrame) -> go.Figure:
    """Создаёт график дневного P/L."""

    daily_pnl = _daily_pnl(trades)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(daily_pnl.index), y=daily_pnl, name="Daily P/L"))
    fig.update_layout(title="Daily P/L", height=340, margin={"l": 40, "r": 24, "t": 56, "b": 40})
    return fig


def _sentiment_figure(trades: pd.DataFrame) -> go.Figure:
    """Создаёт график распределения сделок по sentiment."""

    counts = trades["sentiment"].dropna().astype(int).value_counts().sort_index() if not trades.empty else pd.Series()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(counts.index), y=list(counts.values), name="Trades"))
    fig.update_layout(title="Распределение sentiment", height=340, margin={"l": 40, "r": 24, "t": 56, "b": 40})
    return fig


def _monthly_table(trades: pd.DataFrame) -> pd.DataFrame:
    """Строит месячную сводку P/L."""

    if trades.empty:
        return pd.DataFrame(columns=["month", "pnl", "trades"])
    result = trades.copy()
    result["month"] = result["source_date"].dt.to_period("M").astype(str)
    return result.groupby("month", as_index=False).agg(pnl=("pnl", "sum"), trades=("pnl", "size"))


def _table_html(title: str, frame: pd.DataFrame) -> str:
    """Рендерит таблицу с заголовком."""

    table = frame.to_html(index=False, classes="data-table", border=0)
    return f"<section><h2>{escape(title)}</h2>{table}</section>"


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

    trades = normalize_trades(trades)
    daily_summary = normalize_daily_summary(daily_summary)
    label = f"{ticker} / {model_dir} / {sentiment_model} / {prompt_id}"
    charts = [
        _figure_html(_equity_figure(trades), include_plotlyjs=True),
        _figure_html(_drawdown_figure(trades), include_plotlyjs=False),
        _figure_html(_daily_pnl_figure(trades), include_plotlyjs=False),
        _figure_html(_sentiment_figure(trades), include_plotlyjs=False),
    ]
    forecast_cols = [
        "source_date",
        "sentiment",
        "action",
        "direction",
        "pnl",
        "train_start",
        "train_end",
        "train_rows",
    ]
    forecast = trades[[column for column in forecast_cols if column in trades.columns]].copy()
    diagnostics = daily_summary[daily_summary["status"].isin(["skipped", "error"])] if not daily_summary.empty else daily_summary
    html = f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(label)}</title>
  <style>
    body {{ margin: 0; font-family: Segoe UI, Arial, sans-serif; background: #f6f7f9; color: #1d2430; }}
    header {{ padding: 24px 32px 12px; background: #ffffff; border-bottom: 1px solid #dde1e7; }}
    main {{ max-width: 1680px; margin: 0 auto; padding: 24px 32px 48px; }}
    h1 {{ margin: 0; font-size: 28px; font-weight: 650; }}
    h2 {{ margin: 28px 0 12px; font-size: 20px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin: 18px 0; }}
    .kpi {{ background: #ffffff; border: 1px solid #dde1e7; border-radius: 6px; padding: 12px 14px; }}
    .kpi-name {{ color: #607085; font-size: 12px; text-transform: uppercase; }}
    .kpi-value {{ font-size: 22px; font-weight: 650; margin-top: 4px; }}
    .chart-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
    .chart-grid > div {{ background: #ffffff; border: 1px solid #dde1e7; border-radius: 6px; }}
    .data-table {{ width: 100%; border-collapse: collapse; background: #ffffff; font-size: 13px; }}
    .data-table th, .data-table td {{ border: 1px solid #dde1e7; padding: 7px 8px; text-align: right; }}
    .data-table th:first-child, .data-table td:first-child {{ text-align: left; }}
  </style>
</head>
<body>
  <header><h1>{escape(label)}</h1></header>
  <main>
    {_kpi_html(_kpi_values(trades, daily_summary))}
    <section class="chart-grid">{''.join(charts)}</section>
    {_table_html("Месячная сводка P/L", _monthly_table(trades))}
    {_table_html("Прогнозы", forecast)}
    {_table_html("Сделки", trades)}
    {_table_html("Диагностика skipped/error дней", diagnostics)}
  </main>
</body>
</html>
"""
    return html


def write_model_report(
    *,
    output_dir: Path,
    trades: pd.DataFrame,
    daily_summary: pd.DataFrame,
    ticker: str,
    model_dir: str,
    sentiment_model: str,
    prompt_id: str,
) -> Path:
    """Пишет walk_forward_report.html в конечную папку эксперимента."""

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "walk_forward_report.html"
    path.write_text(
        build_model_html(
            trades=trades,
            daily_summary=daily_summary,
            ticker=ticker,
            model_dir=model_dir,
            sentiment_model=sentiment_model,
            prompt_id=prompt_id,
        ),
        encoding="utf-8",
    )
    return path


def discover_model_report_paths(results_root: Path) -> list[Path]:
    """Находит все модельные walk_forward_report.html под results/."""

    return sorted(results_root.glob("*/*/*/walk_forward_report.html"))


def open_reports_in_chrome(chrome_path: Path, reports: list[Path]) -> None:
    """Открывает все HTML-отчёты в одном новом окне Chrome."""

    if not reports:
        return
    subprocess.Popen([str(chrome_path), "--new-window", *[str(path) for path in reports]])


def _read_csv_if_exists(path: Path) -> pd.DataFrame:
    """Читает CSV, если файл существует."""

    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _read_summary_json(path: Path) -> dict[str, Any]:
    """Читает summary.json, если файл существует."""

    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_reports_for_configs(results_root: Path, configs: list[Any]) -> list[Path]:
    """Строит HTML-отчёты для списка модельных конфигураций."""

    reports: list[Path] = []
    for config in configs:
        output_dir = config.model_output_dir
        trades = _read_csv_if_exists(output_dir / "trades.csv")
        daily_summary = _read_csv_if_exists(output_dir / "daily_summary.csv")
        summary = _read_summary_json(output_dir / "summary.json")
        sentiment_model = str(summary.get("sentiment_model") or config.ollama_model)
        report = write_model_report(
            output_dir=output_dir,
            trades=trades,
            daily_summary=daily_summary,
            ticker=config.ticker,
            model_dir=config.model_dir,
            sentiment_model=sentiment_model,
            prompt_id=config.prompt_id,
        )
        reports.append(report)
    return sorted(path for path in reports if path.is_relative_to(results_root) or path.exists())


@app.command()
def main(
    tickers: str | None = typer.Option(None, "--tickers", help="Тикеры через запятую."),
    models: str | None = typer.Option(None, "--models", help="Модели через запятую или all."),
    settings_path: Path = typer.Option(Path("settings.yaml"), "--settings", help="Путь к settings.yaml."),
    no_open_browser: bool = typer.Option(False, "--no-open-browser", help="Не открывать Chrome после сборки."),
    chrome_path: Path = typer.Option(DEFAULT_CHROME_PATH, "--chrome-path", help="Путь к chrome.exe."),
) -> None:
    """Точка входа CLI: строит модельные отчёты и открывает их в Chrome."""

    settings = load_project_settings(settings_path)
    root = settings_path.resolve().parent
    configs = build_model_run_configs(
        settings,
        tickers=None if tickers is None else [item.strip() for item in tickers.split(",") if item.strip()],
        models=None if models is None else (["all"] if models.strip() == "all" else [item.strip() for item in models.split(",") if item.strip()]),
        root=root,
    )
    reports = build_reports_for_configs(root / "results", configs)
    if not reports:
        reports = discover_model_report_paths(root / "results")
    if not no_open_browser:
        open_reports_in_chrome(chrome_path, reports)
    typer.echo(f"Готово: {len(reports)} HTML-отчётов")


if __name__ == "__main__":
    app()
