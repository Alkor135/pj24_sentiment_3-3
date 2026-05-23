# pj24_sentiment_3-3
Бэктест торговых стратегий на основе настроения рынка с изменяемым промптом.

## Назначение

Проект предназначен для экспериментов с разными prompt-шаблонами sentiment-анализа и walk-forward бэктестами по тикерам `mix` и `rts`.

Активный промпт задаётся в `settings.yaml` через `sentiment.prompt_id` и `sentiment.prompt_template`. Диапазон sentiment фиксируется настройками `sentiment.scale_min: -3` и `sentiment.scale_max: 3`.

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

Без открытия браузера:

```powershell
.venv\Scripts\python.exe -m sentiment_lab.report --no-open-browser
```

Артефакты одного эксперимента лежат в `results/<ticker>/<model>/<prompt_id>/`. В каждой конечной папке создаются `sentiment_scores.pkl`, `trades.csv`, `trades.xlsx`, `summary.json` и `walk_forward_report.html`.

Сводные файлы всего запуска лежат в `results/_summary/<prompt_id>/`.
