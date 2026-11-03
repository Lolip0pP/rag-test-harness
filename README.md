# RAG Test Harness

Сравнительный тестовый стенд для оценки трёх режимов обработки документов в OpenWebUI:

| Режим | Что измеряется |
|---|---|
| `full_context` | документ целиком в контекст (без RAG, bypass индексации) |
| `rag_vector` | RAG только с векторным поиском (embedding через LiteLLM API) |
| `rag_hybrid` | RAG hybrid search: векторный + BM25 с весами (по умолчанию 0.7 / 0.3) |

Reranker **включён всегда** (на стороне OpenWebUI, отключить нельзя). Все модели
(LLM для ответов, embedding, reranker, модель-судья) идут через **LiteLLM API**.

Набор тестовых файлов (12 штук, нарастающая сложность: PDF S1–S6, XLSX S1–S6)
генерируется вместе с **seed-фактами** (конкретные числа, имена, даты) и
вопросами с известными правильными ответами (ground truth). По каждому
`(файл × вопрос × режим)` строится отдельный чат; качество оценивается тремя
независимыми методами (exact match, LLM-as-judge, сводная рубрика) и
сводится в таблицу и HTML-отчёт для архитектора.

## Быстрый старт

```bash
# 1. Окружение
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt        # Windows
pip install -r requirements.txt                      # Linux/macOS

# 2. Конфигурация
copy .env.example .env        # и заполнить ключи (API_URL, BEARER, OPENWEBUI_API_KEY, ...)

# 3. Preflight (OpenWebUI /health, LiteLLM /v1/models, RAG-smoke end-to-end)
python -c "import sys; sys.path.insert(0, '.'); from client.preflight import preflight; preflight()"

# 4. (Однократно) генерация тестовых документов + ground truth
python generation/build_all.py

# 5. Полный прогон: 12 файлов × 3 режима → оценка → отчёт
python main.py

# Варианты:
python main.py --files PDF-S1 XLSX-S3      # только выбранные файлы
python main.py --modes rag_vector          # только выбранные режимы
python main.py --workers 4 --skip-preflight
```

Результаты каждого прогона: `results/run_YYYYmmdd_HHMMSS/`
(`results.jsonl` — сырые ответы, `<run>.csv` — итоговая таблица,
`<run>.json` — полный аудит, `<run>.html` — интерактивный отчёт,
`<run>_summary.csv` — сводка по режимам, `run_meta.json` — конфигурация).

Проверка статуса фонового прогона: `tail -f results/full_run.log`
(или `Get-Content results\full_run.log -Wait` в PowerShell).

## Архитектура

```mermaid
graph TB
    subgraph Gen[Фаза 1 · Генерация]
        SPECS[specs.py<br/>спецификации S1–S6] --> PDFG[pdf_generator<br/>reportlab]
        SPECS --> XLG[xlsx_generator<br/>openpyxl]
        PDFG --> DOCS[ground_truth/docs<br/>12 файлов]
        XLG --> DOCS
        SPECS --> DB[ground_truth/questions.db.json<br/>facts + вопросы, 60 шт.]
    end

    subgraph Client[client]
        OW[openwebui.py<br/>upload / retrieval / chat]
        LT[litellm.py<br/>chat / judge]
        PF[preflight.py<br/>health + RAG smoke]
    end

    subgraph Run[Фаза 2 · Runner]
        RUN[runner/run.py<br/>file × question × mode,<br/>отдельный чат на задачу]
    end

    subgraph Eval[Фаза 3 · Evaluation]
        EX[exact_match.py<br/>детерминированная метрика]
        JG[llm_judge.py<br/>LLM-as-judge]
        RB[rubric.py<br/>composite-скор]
        AG[aggregator.py<br/>polars DataFrame]
    end

    RPT[report/report.py<br/>HTML + plotly + summary.csv]

    OWS[OpenWebUI 0.11.4<br/>vector DB + BM25 + reranker]
    LLML[LiteLLM API<br/>LLM / embedding / rerank]

    DB --> RUN
    DOCS --> RUN
    OW --> OWS
    OWS --> LLML
    LT --> LLML
    RUN --> OW
    RUN --> OUT[results/run_TS/results.jsonl]
    OUT --> EX
    OUT --> JG
    EX --> RB
    JG --> RB
    RB --> AG
    AG --> RPT
    PF --> OWS
    PF --> LLML
```

## Пайплайн

### Фаза 1. Генерация тестовых файлов (`generation/`)

Каждый спецификационный файл (PDF-S1…S6, XLSX-S1…S6) содержит нарастающую
сложность (таблицы, картинки, формулы, merged cells, объём) и **seed-факты**,
которые затем превращаются в вопросы. Генерация детерминирована (seed),
ground truth живёт в `questions.db.json` — его можно дополнять вручную:
закинуть свой PDF/XLSX в `ground_truth/docs/` и добавить запись в DB
(поля: `question`, `expected`, `q_type`, `expected_type`).

```mermaid
flowchart LR
    A[specs.py<br/>ALL_SPECS: страницы/строки,<br/>таблицы, картинки, seed-факты] --> B{тип}
    B -->|PDF| C[pdf_generator.py<br/>reportlab: текст + таблицы<br/>+ схемы (vector graphics)]
    B -->|XLSX| D[xlsx_generator.py<br/>openpyxl: формулы,<br/>merged cells, условное форматирование]
    C --> E[docs/PDF-SN.pdf<br/>+ facts: page, field, value,<br/>question, answer]
    D --> F[docs/XLSX-SN.xlsx<br/>+ facts]
    E --> G[questions.db.json<br/>12 файлов / 60 вопросов]
    F --> G
```

| ID | Страниц / строк | Фичи | ~Размер |
|---|---|---|---|
| PDF-S1 | 2–3 | текст, 1 таблица | ~0.1 МБ |
| PDF-S2 | 5–7 | текст, 2 таблицы | ~0.5 МБ |
| PDF-S3 | 12–15 | 4 таблицы, 2 картинки | ~2 МБ |
| PDF-S4 | 25–30 | 6 таблиц, 3 картинки | ~5.8 МБ |
| PDF-S5 | 45–50 | 10 таблиц, 5 картинок | ~8.6 МБ |
| PDF-S6 | 60–80 | 15 таблиц, 8 картинок, формулы | ~13.6 МБ |
| XLSX-S1 | 20 × 5 | простая таблица | ~10 КБ |
| XLSX-S2 | 100 × 8 | формулы (SUM, VLOOKUP) | ~30 КБ |
| XLSX-S3 | 1 000 × 12 | merged cells, 2 листа | ~150 КБ |
| XLSX-S4 | 5 000 × 15 | формулы + условное форматирование | ~0.5 МБ |
| XLSX-S5 | 20 000 × 20 | 3 листа, pivot-ready | ~2.2 МБ |
| XLSX-S6 | 100 000 × 25 | большие числа (макросов нет) | ~14 МБ |

### Фаза 2. Runner — запуск тестов (`runner/run.py`, `client/`)

Правила:
- **каждый `(файл × вопрос × режим)` — отдельный чат-запрос** (без истории);
- файл **загружается один раз** (индекс общий для трёх режимов файла)
  и удаляется после;
- при `status != ok` — лог + **ретраем 1 раз** (по медленности ответа ретраев нет);
- жёсткий лимит на 1 запрос — `REQUEST_TIMEOUT_S` (wall clock, по умолчанию
  180 с): по превышении статус `error`, в поле `error` — `hard_timeout: ...`;
- лимит ожидания индексации — `INDEX_TIMEOUT_S` (180 с).
- `full_context` на больших файлах: оценка токенов > `CONTEXT_LIMIT_TOKENS`
  → статус **`out_of_context`** — валидный результат, а не ошибка.

Контекст для LLM собирает раннер (chat OpenWebUI — это прокси в LiteLLM):
`full_context` — весь извлечённый текст файла; `rag_vector` / `rag_hybrid` —
результат `POST /api/v1/retrieval/query/doc` (vector; vector+BM25 с весом),
т.е. в цепочке всегда работает embedding → [BM25] → **reranker** (невыключаемый).

```mermaid
sequenceDiagram
    participant R as runner
    participant OW as OpenWebUI
    participant LT as LiteLLM
    R->>OW: POST /api/v1/files/ (upload 1 раз на файл)
    OW->>LT: embedding (индексация, async)
    loop polling wait_indexed
        R->>OW: GET /api/v1/files/{id} (status == completed?)
    end
    par каждый (вопрос × режим) — параллельно, workers = MAX_WORKERS
        alt full_context
            R->>OW: POST /chat/completions (весь текст в промпте)
        else rag_vector / rag_hybrid
            R->>OW: POST /retrieval/query/doc (k, k_reranker, r, hybrid, bm25_weight)
            OW->>LT: query-embedding (+ BM25 при hybrid) + rerank
            OW-->>R: documents + metadatas (+ distances)
            R->>OW: POST /chat/completions (фрагменты в промпте)
        end
        OW->>LT: LLM-ответ
        alt status != ok
            R->>OW: ретраем (1)
        end
    end
    R->>OW: DELETE /api/v1/files/{id}
```

### Фаза 3. Evaluation и отчёт (`evaluation/`, `report/`)

Три независимых метода:
- **3a. `exact_match.py`** — детерминированная метрика для `numeric` / `factual`
  (парсинг чисел с русскими/английскими разделителями, fuzzy-сверка строк).
  Бесплатна и быстра: показывает «железо» без субъективности LLM.
- **3b. `llm_judge.py`** — LLM-as-a-judge (модель `JUDGE_MODEL`, может быть
  отлична от решателя): `accuracy` / `completeness` / `no_halluc` (0, 0.5, 1)
  + verdict. Запускается параллельно (4 воркера). Судит только `status == ok`.
- **3c. `rubric.py`** — агрегация: для объективных типов
  `composite = 0.5·exact + 0.5·judge_avg`, для остальных — `judge_avg`.

`aggregator.py` сводит всё в единый **polars DataFrame** →
`<run>.csv` + `<run>.json` (полные ответы для ручного аудита).
`report/report.py` строит HTML с plotly-графиками (composite по режимам,
латентность, качество от размера файла, heatmap file × mode) и
`<run>_summary.csv` — таблицу для архитектора.

```mermaid
flowchart TB
    J[results.jsonl<br/>180 записей] --> EX[3a exact_match<br/>numeric / factual]
    J --> JG[3b llm_judge<br/>4 воркера, JUDGE_MODEL]
    EX --> RB[3c rubric<br/>composite = w·exact + w·judge]
    JG --> RB
    RB --> AG[aggregator<br/>polars DataFrame]
    AG --> CSV[run_TS.csv + run_TS.json]
    AG --> RPT[report.py<br/>HTML + plotly + summary.csv]
```

**Схема итоговой таблицы** (`run_TS.csv`):

`file_id | file_type | file_size_mb | n_pages_or_rows | question_id | q_type |
mode | answer | expected | exact | accuracy | completeness | no_halluc |
verdict | composite | latency_ms | tokens_in | tokens_out | status`

### Структура репозитория

```
config.py               # все настройки (.env + параметры режимов)
main.py                 # полный цикл: preflight → прогон → оценка → отчёт
test_api.py, test.ipynb # ручная проверка подключения моделей (LiteLLM)
client/                 # openwebui.py (API), litellm.py, preflight.py
generation/             # specs + генераторы PDF/XLSX + build_all.py
ground_truth/           # docs/ (12 файлов) + questions.db.json (60 вопросов)
runner/run.py           # прогон file × question × mode
evaluation/             # exact_match, llm_judge, rubric, aggregator, evaluate
report/report.py        # HTML-отчёт + сводка
results/                # артефакты прогонов (gitignore)
```

### Особенности OpenWebUI 0.11.4 (проверено на инстансе)

- upload: **`POST /api/v1/files/`** (не `/files/upload`);
- удаление: **`DELETE /api/v1/files/{id}`**;
- OpenAPI-спека и swagger отключены;
- `POST /api/v1/retrieval/query/doc` возвращает сериализованный `SearchResult`:
  vector-ответ — `{ids, documents, metadatas}`;
  **hybrid-ответ — `{distances, documents, metadatas} (без ключа ids)`**;
  текст чанка приходит в `documents`;
- chat-эндпоинт — прокси в LiteLLM: поле `files` / `[FILE id]` в сообщение
  контекст не подставляет, поэтому контекст собирает раннер;
- RAG-конфиг сервера (CHUNK_SIZE, TOP_K, порог, BM25-вес, внешняя
  embedding/rerank модель) снимается `GET /api/v1/retrieval/config` и
  фиксируется в `run_meta.json` каждого прогона.

## Статус

### ✅ Сделано и проверено

- генерация всех 12 файлов с seed-фактами и 60 ground-truth вопросов
  (размеры в пределах спецификации);
- preflight end-to-end: upload → индексация (~3 с) → retrieval нашёл
  контрольный факт → LLM ответил верно; сверка фактической embedding-модели
  с `.env`;
- полный цикл `main.py` на пилоте (PDF-S1, 3 режима × 5 вопросов):
  15/15 `ok`, CSV/JSON/HTML-отчёт без ошибок;
- учтены все quirks OpenWebUI 0.11.4 (см. выше) — парсер retrieval
  валиден и для vector-, и для hybrid-ответа.

### ⚠️ Сделано, требует дополнительной проверки

- **полный прогон 12 файлов** (запущен 29.10, лог `results/full_run.log`) —
  корректность на больших PDF (S4–S6) и XLSX;
- поведение **`out_of_context`** на больших PDF в `full_context`
  (порог `CONTEXT_LIMIT_TOKENS=128000`, оценка по `chars/3.5`);
- **индексация XLSX-S6** (100k строк): время, лимиты векторного хранилища;
- феномен **`rag_hybrid` < `rag_vector`** на малом PDF-S1 (BM25-компонента
  тянет «заполнительные» чанки) — подтвердить/опровергнуть на полном наборе;
- **`JUDGE_MODEL` сейчас совпадает с решателем** (Qwen3.8-27B) — для чистоты
  оценки нужен другой судья (слот в `.env` есть).

### 📋 Впереди

- прогон с независимой моделью-судьёй и повторное сравнение;
- абляции: BM25-вес (0.3 / 0.5 / 0.7), `TOP_K`, `K_RERANKER`;
- ручные вопросы по реальным (несгенерированным) документам — механизм в
  `questions.db.json` есть, прогнать на практике;
- стоимость (tokens) как отдельная ось отчёта;
- упаковка: Docker / запуск по расписанию / уведомления о завершении.
