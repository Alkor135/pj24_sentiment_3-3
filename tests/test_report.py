from pathlib import Path
from unittest.mock import patch

import pandas as pd

from sentiment_lab.report import build_model_html, discover_model_report_paths, open_reports_in_chrome, write_model_report


def _sample_trades() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source_date": "2025-04-01",
                "ticker": "MIX",
                "model_dir": "gemma3_12b",
                "sentiment_model": "gemma3:12b",
                "prompt_id": "baseline_3",
                "sentiment": 2,
                "action": "follow",
                "direction": "LONG",
                "pnl": 10,
                "train_start": "2025-03-01",
                "train_end": "2025-03-31",
                "train_rows": 20,
            },
            {
                "source_date": "2025-04-02",
                "ticker": "MIX",
                "model_dir": "gemma3_12b",
                "sentiment_model": "gemma3:12b",
                "prompt_id": "baseline_3",
                "sentiment": -1,
                "action": "invert",
                "direction": "LONG",
                "pnl": -4,
                "train_start": "2025-03-02",
                "train_end": "2025-04-01",
                "train_rows": 21,
            },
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
