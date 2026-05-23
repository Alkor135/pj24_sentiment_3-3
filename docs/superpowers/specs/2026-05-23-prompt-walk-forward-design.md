# Дизайн Экспериментального Walk-Forward Проекта

## Цель

Создать компактный проект для экспериментов с LLM-промптами sentiment-анализа и walk-forward бэктестами по двум тикерам: `mix` и `rts`.

Проект основан на рабочих идеях из `C:\Users\Alkor\VSCode\pj19_sentiment_test_model`, но не должен копировать старую схему с десятками одинаковых скриптов в каждой папке модели. Папки тикеров, моделей и промптов остаются как структура хранения артефактов, а Python-код становится общим и параметризуемым через `settings.yaml`.

## Главные Решения

- Активный промпт хранится в корневом `settings.yaml` в секции `sentiment.prompt_template`, по образцу `C:\Users\Alkor\VSCode\pj22_btc\settings.yaml`.
- Для каждого эксперимента задаётся `sentiment.prompt_id`.
- `prompt_id` обязательно входит в путь к `sentiment_scores.pkl` и в путь результатов walk-forward.
- Диапазон sentiment уменьшается до `-3..3` и задаётся настройками `sentiment.scale_min` и `sentiment.scale_max`.
- Одновременно активен один `prompt_template`; альтернативные промпты пользователь может хранить закомментированными в `settings.yaml`.
- Тикеры проекта: только `mix` и `rts`.
- Локальные LLM-модели: все модели, перечисленные в старых `mix/settings.yaml` и `rts/settings.yaml`.
- Основной бэктест: только дневной walk-forward.
- Live-торговля, обычный backtest, combine, OOS и отчёты сравнения старого проекта не входят в первую версию.

## Структура Проекта

Целевая структура кода:

```text
settings.yaml
sentiment_lab/
  __init__.py
  config.py
  sentiment_analysis.py
  walk_forward_core.py
  walk_forward_run.py
  report.py
tests/
```

Целевая структура артефактов:

```text
results/
  mix/
    gemma3_12b/
      baseline_3/
        sentiment_scores.pkl
        trades.csv
        trades.xlsx
        summary.json
        walk_forward_report.html
    qwen3_14b/
      baseline_3/
        sentiment_scores.pkl
        trades.csv
        trades.xlsx
        summary.json
        walk_forward_report.html
  rts/
    gemma3_12b/
      baseline_3/
        sentiment_scores.pkl
        trades.csv
        trades.xlsx
        summary.json
        walk_forward_report.html
  _summary/
    baseline_3/
      summary.csv
      summary.xlsx
      walk_forward_summary.xlsx
```

Папки `results/<ticker_lc>/<model_dir>/<prompt_id>/` являются конечными папками экспериментов. В каждой такой папке лежат sentiment PKL, walk-forward сделки, JSON summary и собственный HTML-отчёт. Папка `results/_summary/<prompt_id>/` хранит только сводные файлы по всему запуску и не заменяет модельные HTML.

## Конфигурация

Корневой `settings.yaml` должен содержать секции:

```yaml
project:
  name: pj24_sentiment_3-3

data:
  db_news_dir: C:/Users/Alkor/gd/db_rss
  markdown_root: C:/Users/Alkor/gd/md_rss_all_oil_gaz
  quote_db_template: C:/Users/Alkor/gd/data_quote_db/{ticker}_futures_day_2025_21-00.db

tickers:
  mix:
    ticker: MIX
    quantity_test: 1
    notional_capital: 105000
    time_start: "21:00:00"
    time_end: "20:59:59"
  rts:
    ticker: RTS
    quantity_test: 1
    notional_capital: 90000
    time_start: "21:00:00"
    time_end: "20:59:59"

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

models:
  gpt-oss_20b:
    enabled: true
    ollama_model: gpt-oss:20b
  gemma3_12b:
    enabled: true
    ollama_model: gemma3:12b
  gemma4_26b:
    enabled: true
    ollama_model: gemma4:26b
  gemma4_31b:
    enabled: true
    ollama_model: gemma4:31b
  gemma4_e2b:
    enabled: true
    ollama_model: gemma4:e2b
  gemma4_e4b:
    enabled: true
    ollama_model: gemma4:e4b
  qwen2.5_14b:
    enabled: true
    ollama_model: qwen2.5:14b
  qwen2.5_7b:
    enabled: true
    ollama_model: qwen2.5:7b
  qwen3.6_35b:
    enabled: true
    ollama_model: qwen3.6:35b
  qwen3_14b:
    enabled: true
    ollama_model: qwen3:14b

walk_forward:
  tickers: [mix, rts]
  models: []
  backtest_start_date: "2025-08-01"
  backtest_end_date: null
  train_months: 6
  min_train_rows: 20
  save_daily_artifacts: false
  keep_going: true
  model_output_dir_template: "results/{ticker_lc}/{model_dir}/{prompt_id}"
  summary_dir_template: "results/_summary/{prompt_id}"
```

Правила:

- `walk_forward.models: []` означает все включённые модели.
- `models.<model>.enabled: false` исключает модель из массовых запусков.
- `prompt_template` поддерживает плейсхолдеры `{ticker}`, `{ticker_lc}`, `{model_dir}`, `{ollama_model}` и `{news_text}`.
- `prompt_id` должен быть коротким безопасным именем папки: латиница, цифры, `_` или `-`.
- Если пользователь меняет `prompt_template`, рекомендуется поменять `prompt_id`.
- `sentiment.token_limit` является порогом предупреждения по оценке длины prompt, а не фактической настройкой контекстного окна Ollama.

## Защита От Смешивания Экспериментов

Каждая строка `sentiment_scores.pkl` должна хранить:

- `prompt_id`
- `prompt_hash`
- `scale_min`
- `scale_max`
- `model_dir`
- `model`
- `ticker`
- `source_date`
- `sentiment`
- `raw_response`
- `prompt`
- `prompt_tokens`
- `content_hash`
- `body`
- `next_body`
- `next_open_to_open`
- `processed_at`

`prompt_hash` считается по фактическому `prompt_template`, `scale_min` и `scale_max`.

Если существующий `pkl` содержит тот же `prompt_id`, но другой `prompt_hash`, скрипт sentiment-анализа должен остановиться с понятной ошибкой. Это защищает от ситуации, когда в одной папке лежат результаты двух разных промптов.

## Sentiment Analysis

Модуль `sentiment_lab/sentiment_analysis.py` заменяет множество старых модельных `sentiment_analysis.py`.

Ответ модели парсится строго как одно число. Значение округляется до целого и ограничивается диапазоном `scale_min..scale_max`.

Пример:

- ответ `2.6` даёт `3`;
- ответ `-3.9` даёт `-3`;
- ответ `4` при диапазоне `-3..3` даёт `3`;
- ответ с пояснениями считается невалидным и пересчитывается в рамках retry-проходов.

`token_limit: 32000` используется как дефолтный порог предупреждения для всех включённых локальных моделей. Если позже потребуется принудительно задавать реальный размер контекста Ollama, это нужно добавлять отдельной настройкой и передавать в `options.num_ctx`, не смешивая с `token_limit`.

CLI должен позволять запуск:

```powershell
.venv\Scripts\python.exe -m sentiment_lab.sentiment_analysis
.venv\Scripts\python.exe -m sentiment_lab.sentiment_analysis --tickers mix --models gemma3_12b
.venv\Scripts\python.exe -m sentiment_lab.sentiment_analysis --tickers mix,rts --models all
```

## Walk-Forward

Модуль `sentiment_lab/walk_forward_core.py` переносит чистую расчётную логику из `pj19/walk_forward/core.py`, но делает диапазон sentiment параметром.

Для каждого тестового дня `D`:

1. Обучающее окно: `D - train_months` до `D - 1 день`.
2. Тестовая строка: только дата `D`.
3. Правила `follow/invert/skip` строятся только по обучающему окну.
4. Тестовый день и будущие даты не попадают в обучение.
5. Результаты модели сохраняются внутри `results/{ticker_lc}/{model_dir}/{prompt_id}/`.
6. Сводные файлы всего запуска сохраняются внутри `results/_summary/{prompt_id}/`.

CLI:

```powershell
.venv\Scripts\python.exe -m sentiment_lab.walk_forward_run
.venv\Scripts\python.exe -m sentiment_lab.walk_forward_run --tickers rts --models gemma3_12b
.venv\Scripts\python.exe -m sentiment_lab.walk_forward_run --start-date 2025-09-01 --train-months 6
```

## Отчёты

Модуль `sentiment_lab/report.py` строит отчёты по конечным папкам `results/{ticker_lc}/{model_dir}/{prompt_id}/`.

Основной HTML-отчёт должен быть не общим dashboard, а отдельной широкой страницей для каждой пары `ticker/model_dir/prompt_id`, по смыслу близкой к модельным HTML-отчётам из `pj19`.

Путь модельного отчёта:

```text
results/{ticker_lc}/{model_dir}/{prompt_id}/walk_forward_report.html
```

Заголовок вкладки браузера (`<title>`) и видимый заголовок страницы (`<h1>`) должны включать:

- тикер;
- модельную папку;
- имя Ollama-модели;
- `prompt_id`.

Пример:

```text
MIX / gemma3_12b / gemma3:12b / baseline_3
```

Модельный HTML-отчёт должен быть широким аналитическим отчётом, а не компактной карточкой. Минимальный состав:

- блок KPI: total P/L, trades, winrate, profit factor, max drawdown, recovery factor, avg trade, best day, worst day;
- equity curve;
- drawdown curve;
- дневной P/L bar chart;
- месячная матрица или месячная сводка P/L;
- распределение сделок по sentiment `-3..3`;
- таблица правил или действий, которые walk-forward выбирал по дням;
- таблица прогнозов/сигналов по дням: `source_date`, `sentiment`, `action`, `direction`, `pnl`, `train_start`, `train_end`, `train_rows`;
- таблица всех сделок;
- диагностический блок skipped/error дней.

Сводные выходы по всему запуску остаются нужны для сравнения моделей:

```text
results/_summary/{prompt_id}/summary.csv
results/_summary/{prompt_id}/summary.xlsx
results/_summary/{prompt_id}/walk_forward_summary.xlsx
```

`walk_forward_summary.xlsx` содержит leaderboard по ключу `ticker + model_dir + prompt_id`, но не заменяет модельные HTML-страницы.

CLI отчётов:

```powershell
.venv\Scripts\python.exe -m sentiment_lab.report
.venv\Scripts\python.exe -m sentiment_lab.report --tickers mix --models gemma3_12b
.venv\Scripts\python.exe -m sentiment_lab.report --no-open-browser
```

По умолчанию после сборки отчётов оркестратор открывает одно новое окно Chrome и передаёт в него все найденные модельные `walk_forward_report.html`. Каждый HTML открывается в отдельной вкладке. Флаг `--no-open-browser` только строит файлы.

## Что Не Переносим Из pj19

Не переносить в первую версию:

- `trade/`
- `beget/`
- `buhinvest_analize/`
- `oos/`
- `compare_backtests/`
- `combine/`
- `ng/`, `si/`, `spyf/`
- корневые `run_all.py`, `run_data_sync.py`, `run_report.py`, `run_report_alfam.py`, `run_report_alfao.py`
- модельные `run_trade.py`
- модельные `sentiment_to_predict.py`
- модельные `rules_recommendation.py`
- модельные `sentiment_group_stats.py`
- обычные модельные `sentiment_backtest.py`

Можно переиспользовать как источник логики:

- `pj19/walk_forward/core.py`
- `pj19/walk_forward/run_walk_forward.py`
- `pj19/walk_forward/report.py`
- типовой `pj19/<ticker>/<model>/sentiment_analysis.py`
- тесты `pj19/tests/test_walk_forward_*.py`

## Тесты

Нужны сфокусированные тесты:

- чтение `settings.yaml` и проверка обязательных секций;
- валидация безопасного `prompt_id`;
- расчёт `prompt_hash`;
- запрет продолжения при конфликте `prompt_id` и `prompt_hash`;
- строгий парсинг sentiment в диапазоне `-3..3`;
- генерация полного диапазона правил `-3..3`;
- walk-forward окно исключает тестовый день;
- `prompt_id` попадает в путь `pkl`;
- `prompt_id` попадает в путь walk-forward результатов;
- модельный HTML-отчёт пишется в папку `results/{ticker_lc}/{model_dir}/{prompt_id}/`;
- `<title>` и `<h1>` модельного HTML содержат тикер, модель и `prompt_id`;
- оркестратор отчётов собирает список модельных HTML и передаёт их в Chrome одним запуском;
- сводный Excel агрегирует строки по `ticker/model_dir/prompt_id`.

## Критерии Приёмки

- В проекте есть один корневой `settings.yaml` с активным `prompt_id` и `prompt_template`.
- Sentiment-оценки пишутся в `results/{ticker_lc}/{model_dir}/{prompt_id}/sentiment_scores.pkl`.
- Walk-forward результаты модели пишутся в `results/{ticker_lc}/{model_dir}/{prompt_id}/`.
- Сводные файлы всего запуска пишутся в `results/_summary/{prompt_id}/`.
- Для каждой пары `ticker/model_dir/prompt_id` создаётся отдельный широкий `walk_forward_report.html`.
- В названии вкладки и заголовке каждого HTML есть тикер, модель и `prompt_id`.
- Оркестратор отчётов открывает модельные HTML в одном новом окне браузера, каждый файл в своей вкладке.
- Диапазон sentiment равен `-3..3` и не зашит в коде константой `-10..10`.
- В проекте нет копий одинаковых Python-скриптов в каждой модельной папке.
- Массовый запуск поддерживает только `mix` и `rts`, но все включённые локальные модели.
- Из старого проекта перенесена только нужная логика, без live-торговли и лишних отчётов.
