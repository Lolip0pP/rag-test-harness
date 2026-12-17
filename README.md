# RAG Test Harness

Сравнительный тестовый стенд для оценки режимов обработки документов в
OpenWebUI (0.11.4):

| Режим | Что измеряется |
|---|---|
| `full_context` | документ целиком в контекст (data.content из OpenWebUI) |
| `rag_vector` | RAG-поиск при `ENABLE_RAG_HYBRID_SEARCH=off` на сервере |
| `rag_hybrid` | RAG-поиск при `ENABLE_RAG_HYBRID_SEARCH=on` на сервере |

## Ключевые принципы

- **RAG-настройки OpenWebUI экзогенны.** CHUNK_SIZE, CHUNK_OVERLAP, TOP_K,
  TOP_K_RERANKER, RELEVANCE_THRESHOLD, HYBRID_BM25_WEIGHT, RAG_FULL_CONTEXT
  и т.п. меняются **вручную в UI OpenWebUI** (Admin → Settings → Documents)
  между прогонами. Харнесс НЕ передаёт их в запрос
  (`/api/v1/retrieval/query/doc` получает только `collection_name` + `query`)
  и фиксирует фактический снимок конфига в `run_meta.json`.
- **Один прогон = одна серверная конфигурация.** `rag_vector` и `rag_hybrid`
  не смешиваются в одном прогоне (режим задаёт глобальный флаг сервера).
- **error / timeout / out_of_context — провал, а не пропуск.** Основная
  метрика `accuracy_all` считает всё, что не `correct`, как 0; все строки
  в знаменателе (survivorship bias убран).
- Каждый вывод отчёта — с 95 % CI (Уилсон) и числом наблюдений.

Документация процесса: `rag-harness-fix-plan.md` (план),
`IMPLEMENTATION-CHECKLIST.md` (статус работ), `RUNS.md` (таблица прогонов).

## Корпус

**v1: PDF-S1..S6** (157 страниц суммарно, 30 вопросов) — **архивный**
корпус (прогоны R0–R3, G-сетка, F1–F2; `--corpus v1`).

**v2: PDF-V2-L02..L192** (8 файлов, 64 вопроса, фаза 2) — **актуальный**
(дефолт `main.py`):
- длина развёрнута 2k → 192k токенов (файл ≈ N токенов, ±3 %);
- факты в позициях 0.10…0.90 (глубина иглы), в прозе и в таблице;
- категории: G (глобальная), L ×3 (L3 — с дистрактором-аналогом:
  значения 2024 и 2023 годов в одном абзаце), M ×2 (multi-hop:
  разность/сумма, эталоны вычисляются и в документе НЕ приводятся),
  N ×2 (тема гарантированно отсутствует → ожидается отказ);
- filler без лексики фактов (blocklist), в воде нет чисел;
- перефразированные вопросы (2.4, JUDGE_MODEL) — `q["rephrased"]` +
  `rephrase_overlap` в БД.

Сборка: `python -m generation.build_all --corpus v1|v2|both`
(дефолт `--corpus` в build_all — v1; v2 уже собран и закоммичен в
`questions.db.json`). Автопроверка: `python tools/verify_v2.py`.
Проходы: `python main.py` (дефолт — **v2**), `--corpus v1` — старый
корпус, `--rephrased` — перефразы. Пересборка перефраз:
`python -m generation.build_rephrased --corpus v2` (модель:
`REPHRASE_MODEL`, по умолчанию JUDGE_MODEL).

XLSX-S1..S6 заархивированы (решение 12.03.2026): Office-пайплайн
извлечения в OpenWebUI 0.11.4 требует spaCy-модель `en_core_web_sm`,
которую контейнер докачивает с GitHub в runtime (нет интернета →
индексация падает/висит), а большие XLSX упираются в `ulimit nofile`
контейнера. Архив: файлы `archive/xlsx/`, вопросы
`ground_truth/questions.db.json.xlsx-archived`, генератор — в
`generation/spec_xlsx.py` + `xlsx_generator.py` (не включён в
`ALL_SPECS`). Включение обратно: раскомментировать импорт в
`generation/specs.py` + spaCy в образе + `--ulimit nofile=65536:65536`.

## Ключевые результаты (корпус v2, 2026-11-09)

Конфиг OpenWebUI: CHUNK_SIZE=10000, CHUNK_OVERLAP=200, TOP_K=20,
TOP_K_RERANKER=6, HYBRID_BM25_WEIGHT=0, rеранкер Nestle/qwen-rerank-06
(external через LiteLLM).

| Прогон (run_dir) | full_context | rag_vector* | rag_hybrid |
|---|---|---|---|
| R2v2 164924 (2 файла, 16 в) | 1.000 | 0.875 | 0.8125 |
| R2v2r 131941 (2 файла, перефразы) | 0.9375 | 0.8125 | 0.875 |
| R3v2 132438 (полный, 64 в) | 1.000 | 0.6719 | 0.7031 |
| R4v2 133656 (полный, перефразы) | 0.9688 | 0.6875 | 0.6875 |
| R5v2 135403 (полный, setting=off) | 1.000 | 0.7031 | — |

* «vector» в R2v2–R4v2 — **на деле hybrid-ветка** (баг payload, см. ниже);
единственный настоящий vector-прогон — R5v2.

**Выводы** (подробно — RUNS.md «Ключевые выводы v2»):

1. **Retrieval-cliff при длине ≥ 64k токенов**: ≤32k — RAG ≈ full;
   128–192k — точечные/мультхоп факты в основном не находятся
   (`context_hit=0`). N-вопросы (отказ) — 16/16 во всех прогонах,
   галлюцинаций нет. full_context стабилен 1.000 (L192 укладывается в
   T_limit=295k).
2. На длинных — **hub-chunk коллапс**: одни и те же 3–4 «общих» чанка с
   якорными цифрами занимают топ-6 почти на всех запросах.
3. **Перефразы ≈ 0** (R3v2 vs R4v2: ±0.015) — лексическая привязка на
   векторном пайплайне почти не bottleneck.
4. Настоящий vector (R5v2, клиентский реранкер 0.6B) ≈ hybrid (серверный
   реранкер 0.6B): 0.7031 vs 0.67–0.70 — при BM25=0 различие не значимо.
5. ⚠️ **Баг payload `hybrid` (найт/фикс 09.11)**: `/query/doc` принимает
   поле `hybrid`, но харнесс его не слал → при серверном
   ENABLE_RAG_HYBRID_SEARCH=on «rag_vector» молча шёл hybrid-веткой.
   До R6v2 все сравнения vector↔hybrid на v2 недействительны.
   Аудит-заметка в run_meta затронутых прогонов; регресс —
   `tests/test_hybrid_payload.py`.

## Быстрый старт

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt        # Windows

copy .env.example .env        # и заполнить ключи (API_URL, BEARER, OPENWEBUI_API_KEY, ...)

# Preflight (OpenWebUI /health, LiteLLM, RAG-smoke, сверка режимов с конфигом)
python -c "import sys; sys.path.insert(0, '.'); from client.preflight import preflight; preflight()"

# (Однократно) генерация тестовых документов + ground truth
# v1 (PDF-S1..S6, по умолчанию) и/или v2 (PDF-V2-L02..L192):
python -m generation.build_all
python -m generation.build_all --corpus v2

# Полный прогон (по умолчанию — корпус v2, все режимы)
python main.py
python main.py --corpus v1                # старый корпус

# Варианты:
python main.py --files PDF-V2-L02 PDF-V2-L32   # только выбранные файлы
python main.py --modes rag_hybrid              # только выбранные режимы
python main.py --rephrased                     # перефразированные вопросы (v2)
python main.py --workers 4 --repeats 3 --skip-preflight
```

Результаты каждого прогона: `results/run_YYYYmmdd_HHMMSS/`
(`results.jsonl` — сырые ответы, `<run>.csv` — итоговая таблица,
`<run>.json` — полный аудит, `<run>.html` — интерактивный отчёт,
`<run>_summary.csv` — сводка по режимам, `run_meta.json` — конфигурация
прогона + снимок настроек OpenWebUI).

## Метрики

- `outcome` — исход строки: `correct | wrong | abstain | error | timeout |
  out_of_context`.
- `correct ∈ {0,1}` — бинарная метрика; `accuracy_all` — доля correct по
  ВСЕМ строкам (основная).
- `answered_rate` — доля ответивших (correct + wrong);
  `acc_given_answered` — доля correct среди ответивших;
  `abstain_rate`, `wrong_rate`, `error_rate`.
- `composite` (0–1) — вторичная, только по ok-строкам (0.5·exact +
  0.5·judge).
- Диагностические: `ctx_tokens` (токены извлечённого текста),
  `prompt_tokens` (usage), `n_chunks`, `chunk_positions`, `finish_reason`,
  `context_hit` (есть ли эталонный ответ в извлечённом контексте:
  retrieval-провал vs ошибка генерации).
- Парные сравнения режимов (при ≥2 режимах в прогоне): McNemar (точный p)
  + парный bootstrap 95 % CI для разности accuracy — печатаются
  `evaluate.py` и идут в JSON.

Токены: `client/tokenizer.py` — каскад `chars_per_token` из `limits.json`
(пересчитывается `tools/find_max_context.py` из `usage.prompt_tokens`
реального проба, если значение правдоподобно) → `transformers.AutoTokenizer`
(Qwen, локальный кэш) → chars/2.5. `CONTEXT_LIMIT_TOKENS` — из
`limits.json` (`tools/find_max_context.py`, сейчас 295 875), override
через env.

## Отчёты

- `python report/report.py <run_dir>` — отчёт по одному прогону.
- `python report/grid_report.py <run_dir> <run_dir> ...` — кросс-рановый
  отчёт по сетке RAG-настроек (фаза 5).
- `python report/architect_report.py <run_dir> <run_dir> ...` —
  итоговый отчёт для архитектора (`results/architect_report.html`):
  резюме с 3 числами и ДИ, сводка accuracy_all/answered/
  acc_given_answered, парные сравнения (McNemar/bootstrap), разбор
  провалов (retrieval vs генерация vs инфраструктура), конфигурация
  каждого прогона (снапшот OpenWebUI из run_meta, LLM, git sha).
- `python tools/config_check.py <RUN_ID>` — сверить текущий конфиг OpenWebUI
  с требованиями прогона из RUNS.md перед запуском.
- `python tools/find_max_context.py` — бинарный поиск максимального
  промпта LLM; пишет `limits.json` (t_limit_tokens — порог
  out_of_context, chars_per_token — калибровка оценки токенов).
- `python tools/build_evolution_report.py` — генератор R&D-отчёта
  `results/evolution_report.html`: самодостаточный single-file (все данные
  — JSON внутри, CDN: Tailwind/Chart.js/marked, открывается без сервера).
  Hero-сравнение Full Context vs финальный RAG (accuracy/latency/токены),
  таймлайн итераций A1–A6/B0–B4 (клик фильтрует разбор вопросов), графики
  эволюции accuracy+токенов и retrieval-клiffa по длине, отдельный разбор
  качества реранкеров (qwen-rerank-06 vs ctxl-rerank-v2), Regression & Fix
  Explorer (Fixed here / Failed here / Все вопросы, траектория по шагам,
  извлечённые чанки с подсветкой эталона), датасет v2/v1, LLM-as-a-judge,
  контекстный лимит, инциденты.

## Диагностика BM25 (гибридный поиск)

OpenWebUI v0.11.4 строит BM25 «в лоб»:
`BM25Okapi([t.split() for t in chunks])` — без lower, без удаления
пунктуации, без стемминга, и BM25 требует точного совпадения токенов.
На русском это почти не работает: измерено (`tools/bm25_probe.py`),
покрытие уникальных токенов вопросов документом **case-sensitive как есть —
29 %, при нормализации — 53 %**; остаток — «мёртвые» токены.

Подтверждено прогонами (RUNS.md): при CHUNK=4000
BM25=0.5 (G3r) — 0.600, чистый вектор BM25=0 (G3v) — 0.767,
а **CHUNK=10000 + BM25=0 (G4v) — 1.000**, финальный прогон F2
(repeats=3, c=2) — full=1.000 / hybrid=1.000.

```bash
python tools/bm25_probe.py            # покрытие по всему корпусу
python tools/bm25_probe.py PDF-S5     # один файл
```

Вывод для эксплуатации: на русской документации `HYBRID_BM25_WEIGHT=0`
(чистый вектор + реранкер) — рабочий режим; гибрид с BM25 0.5 работает
против (см. 5 «выпадений» G3r→G3v в `chunk_positions`).

## Диагностика индексации

Если файл «зависает» в индексации (`indexing timeout`, `status=pending`):

```bash
python tools/diag_index.py --list            # что сейчас в хранилище
python tools/diag_index.py <файл> --keep     # загрузить + поллить со статусами
python tools/diag_index.py --clean           # почистить файлы харнесса
```

При сбое индексации раннер НЕ удаляет файл (доказательство остаётся в
`data.error` и в логе). Известные корневые причины (инфраструктура
OpenWebUI, не харнесс):

- `Failed to download spaCy model en_core_web_sm` — у контейнера нет
  выхода в интернет; модель spaCy нужна для разбивки текста (ломает XLSX,
  PDF не зависят от неё). Лечение: положить `en_core_web_sm` в образ
  контейнера (`python -m spacy download en_core_web_sm`).
- `Cannot connect to host litellm.ai.nestle.ru … [Too many open files]` —
  исчерпан `ulimit nofile`: `--ulimit nofile=65536:65536` + рестарт.

## Тесты

```bash
python -m unittest discover -s tests -v
```

## Архитектура

```
client/    openwebui.py (files, retrieval, chat) · litellm.py (chat/judge/rerank)
           tokenizer.py (оценка токенов) · preflight.py (health + RAG smoke)
runner/    run.py — file × question × mode × repeat, отдельный чат на задачу
evaluation/ exact_match · llm_judge · rubric (исходы) · stats (CI, сводка)
           aggregator (polars) · evaluate (конвейер)
generation/ PDF (reportlab) + ground truth (questions.db.json);
            XLSX-генератор заархивирован (см. «Корпус»)
report/    report.py (HTML, plotly) · grid_report.py (кросс-ран, фаза 5)
tools/     config_check · grid_planner · find_max_context · check_answerable · ...
vision_bench/  Vision-бенчмарк: Nemotron vs Qwen3.8 (PNG → модели → exact match)
```

## Vision-bench (Nemotron vs Qwen3.8)

Сравнительный бенчмарк качества распознавания картинок и текста в PDF.
PDF → PNG (PyMuPDF, 150 DPI) → обе модели (Nemotron / Qwen3.8) →
exact match + latency + compression_check (детект bad render).

### Запуск

```bash
python -m vision_bench.main                  # все файлы
python -m vision_bench.main --files V3-S1    # только выбранные
python -m vision_bench.main --workers 4      # параллельных запросов
python -m vision_bench.main --dpis 150 200   # матрица DPI за один прогон
python -m vision_bench.main --judge          # LLM-судья для промахов exact match
```

### Категории контента (text / table / chart / image)

Каждый вопрос в `vision_questions.db.json` несёт опциональное поле
`"category"`: `text` | `table` | `chart` | `image`. Вопросы без поля
(напр. STMT-TB-1) попадают в бакет `unknown` — обратная совместимость
со старыми БД и прогонами. `evaluate.py` и HTML-отчёт дают все метрики
(`accuracy_all`, `accuracy_good`, `fallback_rate`, `latency_p50/p95`)
в разрезе каждой категории и каждого DPI матрицы.

### LLM-as-a-Judge для промахов exact_match

Детерминированный exact match ненадёжен для графиков/картинок (значение
на месте, но сопоставлено не тому объекту). Флаг `--judge` (env
`VISION_JUDGE=1`) включает судью ТОЛЬКО для промахов
категорий `VISION_JUDGE_CATEGORIES` (по умолчанию `chart,image`):
предпочтительная модель — `CLOUD/GLM-5.3-Flash` (env
`VISION_JUDGE_MODEL`); если её нет в каталоге LiteLLM — fallback на
`JUDGE_MODEL` (NESTLE/Qwen3.6) только после явного подтверждения в
консоли `[y/N]` (для CI — `VISION_JUDGE_ALLOW_FALLBACK=1`; отказ —
судья отключается, exact match продолжает работать):
`accuracy_all` (exact) остаётся первичной метрикой, рядом считается
`accuracy_all_judge` (exact ∪ judge-спасённые промахи). См.
`vision_bench/evaluation/judge.py`.

### Внешний сабсет ParseBench

```bash
python -m vision_bench.import_benchmark --dry-run       # план без скачивания PDF
python -m vision_bench.import_benchmark                 # 15 стр. x 4 категории = 60
python -m vision_bench.import_benchmark --per-category 10
```

Стратифицированный сабсет [llamaindex/ParseBench](https://huggingface.co/datasets/llamaindex/ParseBench):
поровну text / table / chart / image-layout, PDF — в
`ground_truth/vision_docs/ext_bench/`, факты — в `vision_questions.db.json`
(префикс `EXT-`, реимпорт заменяет только EXT-записи). Сетевая ошибка
-> SystemExit с кратким сообщением.

### Метрики

| Метрика | Описание |
|---|---|
| `accuracy_all` | Доля correct (все страницы) |
| `accuracy_good` | Доля correct (только good pages, без bad_render) |
| `fallback_rate` | Доля bad_render страниц (compression ratio ≥ 6.0) |
| `latency_p50/p95` | Wall-clock на страницу (ms) |
| `accuracy_*_judge` | То же с judge-спасением промахов (при --judge) |

Все метрики даются: общим итогом, по категориям (`by_category`),
по DPI (`by_dpi`, внутри — по категориям).

### Структура

```
vision_bench/
  config.py           # env vars, DPI, RENDER_WORKERS, пороги compression
  render.py           # PyMuPDF → PNG (ProcessPool + single-process fallback)
  prompts.py          # TASK_PROMPT (Nemotron), FALLBACK_PROMPT (Qwen)
  compression_check.py # zlib-ratio детект повторяющихся блоков (bad render)
  parse_nemotron.py   # <predict_*> теги → markdown
  client_vision.py    # LiteLLM vision (image_url + base64 PNG)
  corpus.py           # генерация тестовых PDF с фактами в картинках
  runner.py           # PDF → PNG → Nemotron/Qwen → results.jsonl
  evaluation/
    exact_match.py    # numeric/text exact match (детерминированная)
    evaluate.py       # accuracy_all, accuracy_good, fallback_rate, latency
  report.py           # HTML-отчёт (сводка + сравнение)
  main.py             # preflight → runner → evaluate → report
  tests/              # 18 тестов
```

### Реальные (не сгенерированные) документы

Файл кладётся в `ground_truth/vision_docs/`, запись с эталонными фактами —
в `ground_truth/vision_questions.db.json` (пример: `STMT-TB-1` — реальная
выписка, 403 стр.). Для многостраничных документов факт можно привязать
к конкретной странице — поле `"page": N` (1-based) в вопросе; без поля
факт проверяется на каждой странице (как в корпусе v3). Smoke-прогон
первых N страниц: `python -m vision_bench.main --files STMT-TB-1 --pages 3`.

### Env (добавить в `.env`)

```
NEMOTRON_BASE_URL=https://litellm.ai.nestle.ru
NEMOTRON_API_KEY=<ключ>
NEMOTRON_MODEL=Nestle/Nemotron-3.5-Parse
VISION_DPI=150
VISION_RENDER_WORKERS=4
```
