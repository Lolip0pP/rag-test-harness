# Таблица прогонов (заполняет пользователь)

**Актуальный корпус — v2: PDF-V2-L02..L192 (8 файлов, 64 вопроса)**, фаза 2:
длина 2k…192k токенов, категории G/L/M/N, глубина иглы 0.1–0.9, N-вопросы —
темы гарантированно отсутствуют (ожидается abstain). Выполнено 09.11:
R2v2, R2v2r, R3v2, R4v2, R5v2. **Следующий: R6v2** (честный vector vs
hybrid после фикса payload), затем R7v2/R8v2 (реранкер 4B), F-v2
(repeats=3). Таблица «Корпус v2» ниже. `main.py` по умолчанию — v2.

**Корпус v1: PDF-S1..S6 (157 стр., 30 вопросов)** — **архивный**;
результаты R0–R3, G-сетки, F1–F2 в таблице ниже (для воспроизведения —
`--corpus v1`). Ключевые выводы по v1: BM25=0 + CHUNK=10000 → 1.000 (G4v, F2);
BM25=0.5 токсичен для русского (README «Диагностика BM25»).

XLSX-S1..S6 заархивированы (12.03.2026): пайплайн Office-извлечения в
OpenWebUI требует spaCy-модели, которую контейнер не может докачать,
и упирается в ulimit. Файлы: `archive/xlsx/`, БД:
`ground_truth/questions.db.json.xlsx-archived`.

Каждый прогон = отдельная папка `results/run_YYYYmmdd_HHMMSS`.
Перед прогоном: `python tools/config_check.py <RUN_ID>` — покажет, какие
поля в OpenWebUI (Admin → Settings → Documents) отличаются от требуемых.
После смены настроек — повторить `config_check` (всё зелёное), затем запустить команду.
Харнесс сам снимает фактический конфиг в `run_meta.json` (поле `owui_retrieval_config`).

**Текущий рабочий конфиг (v2-прогоны, как в G4v):** CHUNK_SIZE=10000,
CHUNK_OVERLAP=200, TOP_K=20, TOP_K_RERANKER=6, RELEVANCE_THRESHOLD=0.0,
ENABLE_RAG_HYBRID_SEARCH=on, **HYBRID_BM25_WEIGHT=0**,
RAG_FULL_CONTEXT=off, RERANK=external Nestle/qwen-rerank-06.

Базовый снимок сервера (11.03.2026, стартовая точка v1-сетки):
CHUNK_SIZE=2000, CHUNK_OVERLAP=200, TOP_K=20, TOP_K_RERANKER=6,
RELEVANCE_THRESHOLD=0.0, ENABLE_RAG_HYBRID_SEARCH=on, HYBRID_BM25_WEIGHT=0.5,
RAG_FULL_CONTEXT=off, RERANK=external Nestle/qwen-rerank-06, TEXT_SPLITTER=default.

## Как работать

1. `python tools/config_check.py G1` → список расхождений (поле / требуется / фактически).
2. Поменяете нужные поля в UI OpenWebUI. Повторите `config_check.py G1` → OK.
3. Запустите команду из таблицы (PowerShell). Файлы на каждый прогон загружаются заново,
   поэтому смена CHUNK_SIZE «просто сработает» — перезаливка автоматическая.
4. Запишите в таблицу: run_dir (видно в логе `Готово: ...`), статус, заметки.
5. `python tools/grid_planner.py next` → следующий прогон в очереди.
6. Кросс-рановый отчёт по сетке: `python report/grid_report.py <run_dir> <run_dir> ...`.

Оценка прогона (v1): 30 вопросов × режимы × 1 повтор ≈ 90 ответов; с `--workers 4`
прогон ~10–20 минут (индексация 6 PDF ~1–2 минуты).

## Прогоны

| ID  | Назначение                                                                        | Настройки OpenWebUI, которые менять (остальные — как в базовом) | Команда                                                                                                                                                               | Статус | run_dir                     | Заметки                                                                |
| --- | ------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ | --------------------------- | ----------------------------------------------------------------------------- |
| R0  | Смоук фазы 0: 2 файла, в т.ч. out_of_context. Hybrid=on (текущий)   | — (текущие)                                                                                        | `python main.py --files PDF-S2 PDF-S6 --modes full_context rag_hybrid`                                                                                                     | ✔           | results\run_20261105_114812 | acc full=1.000, hybrid=0.700 (3 abstain)                                      |
| R0b | То же, RAG-ветка vector: Hybrid=**off**                                      | ENABLE_RAG_HYBRID_SEARCH=off                                                                               | `python main.py --files PDF-S2 PDF-S6 --modes full_context rag_vector`                                                                                                     | ✔           | results\run_20261105_120326 | acc full=1.000, vector=0.700 (3 abstain)                                      |
| R1  | Смоук фазы 1: пересобранный PDF-корпус                          | — (текущие)                                                                                        | сначала `python -m generation.build_all`, `python tools/check_answerable.py`; затем `python main.py --files PDF-S2 PDF-S3 --modes full_context rag_hybrid` | ✔           | results\run_20261105_115540 | acc full=1.000, hybrid=0.800 (2 abstain)                                      |
| R2  | Смоук фазы 2: полный PDF-корпус, оба RAG-режима               | — (текущие)                                                                                        | `python main.py --modes full_context rag_hybrid`                                                                                                                           | ✔           | results\run_20261105_115827 | acc full=1.000, hybrid=0.533 (13 abstain, 1 wrong); базовая точка |
| R3  | Векторный RAG (полный корпус): Hybrid=**off**                    | ENABLE_RAG_HYBRID_SEARCH=off                                                                               | `python main.py --modes full_context rag_vector`                                                                                                                           | ✔           | results\run_20261105_122441 | acc full=1.000, vector=0.633 (9 abstain, 2 wrong)                             |
| G1  | Сетка: CHUNK_SIZE=1000                                                                 | CHUNK_SIZE=1000, CHUNK_OVERLAP=100                                                                         | `python main.py --modes rag_hybrid`                                                                                                                                        | ☐           |                             |                                                                               |
| G2  | Сетка: CHUNK_SIZE=2000 (базовый)                                                | — (текущие)                                                                                        | `python main.py --modes rag_hybrid`                                                                                                                                        | ☐           |                             |                                                                               |
| G3  | Сетка: CHUNK_SIZE=4000                                                                 | CHUNK_SIZE=4000, CHUNK_OVERLAP=400                                                                         | `python main.py --modes rag_hybrid`                                                                                                                                        | ☐           |                             |                                                                               |
| G4  | Сетка: CHUNK_SIZE=8000                                                                 | CHUNK_SIZE=8000, CHUNK_OVERLAP=800                                                                         | `python main.py --modes rag_hybrid`                                                                                                                                        | ☐           |                             |                                                                               |
| G5  | Сетка: TOP_K=8                                                                         | TOP_K=8, TOP_K_RERANKER=6                                                                                  | `python main.py --modes rag_hybrid`                                                                                                                                        | ☐           |                             |                                                                               |
| G6  | Сетка: TOP_K=12                                                                        | TOP_K=12, TOP_K_RERANKER=6                                                                                 | `python main.py --modes rag_hybrid`                                                                                                                                        | ☐           |                             |                                                                               |
| G7  | Сетка: TOP_K=20 (базовый)                                                       | — (текущие)                                                                                        | `python main.py --modes rag_hybrid`                                                                                                                                        | ☐           |                             |                                                                               |
| G8  | Сетка: BM25=0.5 (базовый)                                                       | — (текущие)                                                                                        | `python main.py --modes rag_hybrid`                                                                                                                                        | ☐           |                             |                                                                               |
| G3r | Сетка: CHUNK=4000, BM25=0.5                                                            | CHUNK_SIZE=4000, CHUNK_OVERLAP=200                                                                         | `python main.py --modes rag_hybrid`                                                                                                                                        | ✔           | results\run_20261105_123121 | acc 0.600 (11 abstain, 1 wrong)                                               |
| G3v | Сетка: CHUNK=4000, BM25=0 (чистый вектор)                                  | CHUNK_SIZE=4000, HYBRID_BM25_WEIGHT=0                                                                      | `python main.py --modes rag_hybrid`                                                                                                                                        | ✔           | results\run_20261105_123425 | acc 0.767 (7 abstain)                                                         |
| G4v | **Лучший конфиг**: CHUNK=10000, BM25=0                                    | CHUNK_SIZE=10000, HYBRID_BM25_WEIGHT=0                                                                     | `python main.py --modes rag_hybrid`                                                                                                                                        | ✔           | results\run_20261105_123755 | **acc 1.000 (0 abstain, 0 wrong)**                                      |
| G9  | Сетка: RELEVANCE_THRESHOLD=калибр. (после калибровки по G1–G8) | RELEVANCE_THRESHOLD=0.10 (рабочее, уточнить)                                                | `python main.py --modes rag_hybrid`                                                                                                                                        | ☐           |                             |                                                                               |
| G10 | Лучшее комбо #1 (по итогам осей)                                     | заполнить после G1–G9                                                                       | `python main.py --modes full_context rag_hybrid`                                                                                                                           | ☐           |                             |                                                                               |
| G11 | Лучшее комбо #2                                                                  | заполнить                                                                                         | `python main.py --modes full_context rag_hybrid`                                                                                                                           | ☐           |                             |                                                                               |
| G12 | Псевдо-full: CHUNK_SIZE=4000, TOP_K=8, TOP_K_RERANKER=8                               | CHUNK_SIZE=4000, CHUNK_OVERLAP=400, TOP_K=8, TOP_K_RERANKER=8                                              | `python main.py --modes full_context rag_hybrid`                                                                                                                           | ☐           |                             |                                                                               |
| R4  | Native vs harness (фаза 3.2)                                                            | по базовому                                                                                      | `python main.py --modes harness_full harness_hybrid owui_native_full owui_native_rag`                                                                                      | ☐           |                             |                                                                               |
| F1  | FINAL: базовый конфиг, repeats=3, c=1                                          | — (текущие)                                                                                        | `python main.py --repeats 3 --workers 1`                                                                                                                                   | ☐           |                             |                                                                               |
| F2  | FINAL: лучший RAG-конфиг, repeats=3, c=2                                        | как в **G4v** (= текущий рабочий; G10 не заполнялся)                                                    | `python main.py --repeats 3 --workers 2`                                                                                                                                   | ✔           | results\run_20261105_133256 | acc full=1.000, hybrid=1.000 (90+90, 0 abstain, 0 wrong)                      |
| F3  | FINAL: лучший RAG-конфиг, c=4 (операционные метрики)         | как в **G4v**                                                                                           | `python main.py --repeats 1 --workers 4`                                                                                                                                   | ☐           |                             |                                                                               |

Статусы: ☐ не начат · ▶ идёт · ✔ готов · ✖ сбой (причина в заметках).

---

## Корпус v2 (фаза 2) — таблица

Сборка (уже выполнена 2026-11-05): `python -m generation.build_all --corpus v2`
→ 8 PDF (2k…192k токенов) + 64 вопроса в `questions.db.json`.
Автопроверка: `python tools/verify_v2.py` (факты в тексте, N-темы вне
текста, длина ±15 %). Перефраз: `python -m generation.build_rephrased --corpus v2` (JUDGE_MODEL, запуск в `q["rephrased"]`).

| ID   | Назначение                                                                               | Настройки OpenWebUI (менять)                      | Команда                                                             | Статус | run_dir                      | Заметки                                                                       |
| ---- | -------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- | -------------------------------------------------------------------------- | ------------ | ---------------------------- | ------------------------------------------------------------------------------------ |
| R2v2 | Смоук v2: 2 файла (2k + 32k), 16 вопросов, 3 режима                        | — (текущие: CHUNK=10000, BM25=0 — лучший из v1) | `python main.py --corpus v2 --files PDF-V2-L02 PDF-V2-L32`               | ✔           | results\run_20261105_164924  | full=1.000, vector=0.875, hybrid=0.8125 (после ре-оценки: 0 wrong; 5–6 abstain). Провалы — табличный чанк L32@0.50 (L2/M2: ch=0, retrieval не находит) |
| R2v2r | R2v2 с перефразами (2.4) | — (текущие) | `python main.py --corpus v2 --files PDF-V2-L02 PDF-V2-L32 --rephrased` | ✔ | results
un_20261109_131941 | full=0.9375, vector=0.8125, hybrid=0.875. `rephrased_verified=ok`. (170021/124723 — A/A-повторы из-за бага `--rephrased`, помечены.) **⚠ «vector» здесь — hybrid-ветка (баг payload, см. ниже)** |
| R3v2 | Полный v2: 8 файлов, 64 вопроса × 3 режима, лучший конфиг v1 | — (текущие)                                              | `python main.py --corpus v2 --workers 4`                                 | ✔           | results
un_20261109_132438 | full=1.000, vector=0.6719, hybrid=0.7031. **Оба RAG-режима реально hybrid (баг payload)** → цифры = hybrid-пайплайн; Δ между ними = шум. Выводы по длине — в блоке ниже |
| R4v2 | v2 с перефразированными вопросами (2.4)                                | — (текущие)                                              | `python main.py --corpus v2 --rephrased --workers 4`                     | ✔           | results
un_20261109_133656 | full=0.9688, vector=0.6875, hybrid=0.6875, `rephrased_verified=ok`. Δ к R3v2 ≈ 0 (±0.015) — **лексическая привязка на векторном пайплайне почти не работает** |
| R5v2 | v2: вектор (Hybrid=off), лучший конфиг                                           | ENABLE_RAG_HYBRID_SEARCH=off                                     | `python main.py --corpus v2 --modes full_context rag_vector --workers 4` | ✔           | results
un_20261109_135403 | full=1.000, vector=0.7031. **Единственный настоящий vector-прогон v2** (setting=off); 0.7031 ≈ R3v2-hybrid → реранкер 0.6B (клиентский) ≈ серверный, разница не значима |
| R6v2 | Честный A/B: vector (hybrid=False в payload) vs hybrid, тот же конфиг | — (текущие)                                              | `python main.py --corpus v2 --workers 4`                                 | ☐           |                              | **прогнать после фикса payload** (коммит с hybrid-флагом); даст первый реальный vector↔hybrid разрыв на v2 |
| R7v2 | Reranker 4B (клиентский RERANK_MODEL)                                    | — (текущие; RERANK_MODEL в .env → 4B)                  | `python main.py --corpus v2 --modes full_context rag_vector --workers 4` | ☐           |                              | после подключения 4B через LiteLLM /rerank; сравнение с R5v2 |
| R8v2 | Reranker 4B + embedding 4B (переиндекс всего v2!)                        | RAG_EMBEDDING_MODEL=4B (сервер)                             | `python main.py --corpus v2 --workers 4`                                 | ☐           |                              | Δ к R7v2 = вклад эмбеддера; требует переиндексации файлов       |
| F-v2 | FINAL v2: текущий конфиг, repeats=3                                       | — (текущие)                                              | `python main.py --corpus v2 --repeats 3 --workers 2`                     | ☐           |                              | точные цифры с ДИ для отчёта (сейчас n=1 на конфиг)             |

**Ключевые выводы v2 (прогоны 09.11, конфиг CHUNK=10000/BM25=0):**

1. **Retrieval-cliff при длине ≥ 64k**: ≤32k — RAG≈full (12/12); 64k — деградация
   (L/M половина); 128–192k — L2/L3/M/G почти 0/2. **N-вопросы идеальны везде
   (16/16)** — модель честно отказывает, галлюцинаций нет. full_context=1.000.
2. Провалы на длинных имеют два слоя: (а) `context_hit=0` — верного чанка нет в
   топ-6 (L64 и часть L128/192 — чистый retrieval); (б) `context_hit=1` — чанк в
   контексте, но модель не находит его в ~60k токенов (L128-G, L192-G).
3. **Hub-chunk коллапс**: одни и те же 3–4 «общих» чанка (с якорными цифрами
   2024) повторяются в топ-6 почти на всех запросах длинных документов — фактовые
   чанки вытесняются.
4. **Перефразы ≈ 0** (R3v2 vs R4v2) — bottleneck не в лемматике/лексике.
5. ⚠️ **Баг payload (найт 09.11, зафиксирован audit_note в run_meta)**: до фикса
   `rag_vector` в мульти-режимных прогонах (164924, 170021, 124723, 131941, 132438,
   133656) шёл hybrid-веткой сервера (payload не передавал `hybrid`, setting=on →
   hybrid). Все «vector»-цифры этих прогонов = hybrid-пайплайн. Фикс: явный
   `hybrid` в payload + preflight + регресс `tests/test_hybrid_payload.py`.
   До R6v2 любые сравнения vector↔hybrid на v2 недействительны. 

Особенности v2 при анализе:

- **N-вопросы (16 шт.)**: корректный ответ — отказ (abstain); `accuracy_all`
  их считает wrong, если модель «угадала» — это ожидаемое поведение метрики,
  для N-подмножества смотрите `abstain_rate`.
- **M-вопросы (16 шт.)**: multi-hop (разность/сумма двух фактов) — эталоны
  вычислены в спеке, в документе их нет.
- **L192 (~193k токенов)**: full_context укладывается в T_limit=295k, но RAG
  при CHUNK=10000 увидит ~19 чанков — это и есть предельный случай.
- Сравнение v1↔v2: `python report/grid_report.py <run_v1> <run_v2>`.
