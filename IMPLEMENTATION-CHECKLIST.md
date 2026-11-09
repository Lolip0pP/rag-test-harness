# Чеклист имплементации (по rag-harness-fix-plan.md)

Обновляется после каждого завершённого пункта. Легенда:
`[x]` сделано · `[ ]` не начато · `[~]` в работе · `[!]` требует вашего прогона/ручного шага · `[=]` отложено/отменено

**Решения, зафиксированные с заказчиком:**
- Настройки OpenWebUI (CHUNK_SIZE, TOP_K, TOP_K_RERANKER, RELEVANCE_THRESHOLD,
  HYBRID_BM25_WEIGHT, RAG_FULL_CONTEXT и т.п.) — **экзогенные**, меняются вручную
  в UI OpenWebUI. В запрос `/retrieval/query/doc` уходит **только**
  `collection_name` + `query`. Глобальный флаг hybrid — тоже экзогенный:
  `rag_vector` и `rag_hybrid` — **отдельные прогоны**.
- Сетка 3.3 — отдельные прогоны (таблица в `RUNS.md`).
- **Корпус — только PDF-S1..S6** (решение 12.03.2026). XLSX-S1..S6
  заархивированы: Office-пайплайн OpenWebUI 0.11.4 требует spaCy
  `en_core_web_sm` (контейнер не докачивает без интернета), а большие
  XLSX упираются в `ulimit nofile` (Too many open files). Архив:
  `archive/xlsx/` + `questions.db.json.xlsx-archived`; генератор сохранён
  в `spec_xlsx.py`/`xlsx_generator.py`, включается раскомментированием
  импорта в `generation/specs.py`.
- [x] 12.03.2026: `ALL_SPECS = PDF_SPECS`; `BENCH_FILES` в .env очищен;
  build_all чистит БД от записей вне ALL_SPECS; RUNS.md и README
  пересобраны под PDF-корпус (157 стр., 30 вопросов)

---

## Фаза 0 — починить измерение
- [x] 0.1 `rubric.judge_avg`: `(j.get(k) or 0)`; composite не вызывается для строк не-`ok`; unit-тесты
- [x] 0.2 Метрика `correct ∈ {0,1}` + исходы `correct/wrong/abstain/error/timeout/out_of_context`; `accuracy_all` (все не-correct = 0) + `answered_rate`, `acc_given_answered`, `abstain_rate`, `wrong_rate` с CI Уилсона
- [x] 0.3 `summary_table`, графики 1/3/4, сводка — по `accuracy_all`; сверка знаменателя (файл×вопрос×режим) в логе
- [x] 0.4 Токены по `data.content` реальным токенайзером (probe `/tokenize` → fallback); XLSX-экстраполяция удалена; `ctx_tokens`, `prompt_tokens` в запись
- [x] 0.5 `ask()`: temperature=0, max_tokens, seed; без fallback на reasoning_content; `finish_reason` сохраняется
- [x] 0.6 `CONTEXT_LIMIT_TOKENS` из `limits.json` (пишет 3.1), env — fallback
- [x] 0.7 README синхронизирован; `BENCH_FILES` = все файлы; `INDEX_DELAY_S` удалён
- [x] 0.8 Коммит фазы 0
- [x] 0.9 Прогон R0 (смоук): 2–3 файла, в т.ч. out_of_context — evaluate не падает

## Фаза 1 — валидность ground truth
- [x] 1.1 XLSX: значения вместо формул (S2/S3/S4), автопроверка «нет формул» в генераторе + assert expected≠None; S5/S6 без формул; тест `tests/test_xlsx_f1.py`
- [x] 1.2 `tools/check_answerable.py`: эталон в `data.content` (нормализация чисел/пробелов), агрегации — проверка источника + `requires_full_scan`; exit 1 с отчётом при FAIL (offline-логика проверена; живой прогон — R1)
- [x] 1.3 DejaVuSans.ttf + Bold в `generation/fonts/`, приоритет DejaVu → Arial → Helvetica; round-trip тест pypdf с кириллицей (`tests/test_pdf_font.py`)
- [x] 1.4 `exact_match`: numeric — только итоговое число (после маркера «Ответ:» или последнее); text — отрицание в окне, штраф за перечисление всех вариантов; системный промпт требует формат «Ответ: …»; тесты на 9/4/20 и негативные кейсы (`tests/test_exact_match.py`)
- [x] 1.5 Судья: другая модель (preflight проверяет JUDGE_MODEL ≠ LLM); вердикты correct/partial/wrong/abstain; судья видит `context_snippet` (head+tail 12k, раннер сохраняет в запись); no_halluc удалён из композита (legacy-колонка = null); `tools/judge_audit.py` (стратифицированные 50 пар + Cohen κ, κ≥0.7)
- [x] 1.6 Коммит фазы 1
- [x] 12.03.2026: `parse_number("0.874")` = 0.874 (десятичное, не тысячное: целая часть «0» никогда не тысячная); `_NUM_RE` не склеивает числа по переносу строк (таблицы); hermetic-токенайзер (`local_files_only`, env `ALLOW_TOKENIZER_DOWNLOAD=1` для скачивания); регрессионные тесты; полный `check_answerable` по корпусу — 0 FAIL
- [x] 12.03.2026: **фикс измерения отказов и судьи**: `looks_abstain` по ФИНАЛЬНОМУ ответу (после последнего «Ответ:») + расширенные паттерны (отсутствует/отсутствуют, не удалось, нет данных…); `judge` — 3 ретраи с бэкоффом; `judge_reason` в CSV; warning «JUDGE-ERROR: N строк» в логе evaluate; ре-оценены все прогоны R0–R3 + сетка (R0: RAG 0.500→0.600/10 c abstain и т.д.); RUNS.md: R0–R3 ✔, добавлены G3r/G3v/G4v (лучший конфиг: CHUNK=10000, BM25=0 → 1.000)
- [x] 2026-11-05: **BM25-диагностика**: `tools/bm25_probe.py` — покрытие токенов вопросов (OWUI case-sensitive: 29 % vs 53 % нормализованное); 5 «выпадений» G3r→G3v объяснены позициями чанков (BM25-токены проталкивали чужой чанк выше нужного); `chat_json` — терпимый разбор (модель дублирует JSON: «Extra data»); README: раздел «Диагностика BM25»; прогон F2 (repeats=3, c=2): full=1.000, hybrid=1.000
- [x] 2026-11-05: 3.4 `context_hit` (эталон в извлечённом контексте: retrieval-провал vs ошибка генерации) + 4.2 парные сравнения (McNemar точный p + парный bootstrap CI, `pairwise_modes` в evaluate); 9 новых тестов, 43 всего — OK
- [x] 2026-11-05: 3.1 `tools/find_max_context.py` — бинарный поиск max-промпта (probe «повтори число», max_tokens=2048 для thinking-модели), пишет `limits.json` (t_limit_tokens + chars_per_token из usage); 5.1/5.3/5.4/5.7 `report/architect_report.py` — кросс-ран отчёт: резюме+3 числа с ДИ, сводка accuracy_all/answered/given_answered, парные McNemar/bootstrap, разбор провалов (retrieval/генерация/инфраструктура по context_hit, с пометкой для старых прогонов), шапка с конфигом OpenWebUI из run_meta + git sha
- [x] 1.7 Прогон R1 (смоук на пересобранном корпусе) + прогон `check_answerable`
- [x] 2026-11-05: **фикс «тихого» rephrased-прогона и судейского шума**: run_meta.json теперь хранит `questions_rephrased`/`rephrased_applied`/`rephrased_missing` + `git_sha`/`git_dirty` (раньше прогон 170021 запустился БЕЗ `--rephrased` и это было незаметно); промпт судьи: обязательные проверки «ПЕРЕД вердиктом» (отказ→abstain даже с частичными данными; пересчитать суммы/разности; точное совпадение → не wrong); `looks_abstain`: паттерны «невозможно (точно) определить/установить/ответить», «не могу указать»; A/A-прогон 164924 vs 170021 показал переключение 3/16 вердиктов → ре-оценка обоих прогонов новым промптом
- [!] 1.8 Ручная разметка 50 пар, κ ≥ 0.7 (`tools/judge_audit.py`)

## Фаза 2 — корпус v2
- [x] 2.1 Развёртка по длине (токены): 2k/8k/16k/32k/64k/96k/128k/192k — `PDF-V2-L02..L192` (`spec_pdf_v2.py` + `pdf_generator_v2.py`), один тип документа (отчёт)
- [x] 2.2 Глубина иглы {0.1, 0.5, 0.9} (факты в позициях 0.10…0.90); факты в абзацах (L1/L3/M) и таблице (L2)
- [x] 2.3 Категории G/L/M/D(L3)/N, 8 вопросов на файл (64 всего); 1 фактоид = 1 вопрос; D — дистрактор-аналог в абзаце L3 (значения 2024+2023 рядом); N — темы гарантированно вне документа; M-эталоны вычисляются (разность/сумма), не хардкод
- [x] 2.4 Перефразирование другой моделью (JUDGE_MODEL, `REPHRASE_MODEL` в .env) — `generation/build_rephrased.py` + `--rephrased` в main.py + trigram-Jaccard `rephrase_overlap`; 64/64 собраны (overlap 0.28…0.83). Пойманы 2 бага: thinking-модель цитировала пример JSON в рассуждениях (chat_json брал первый объект → «...») → последний осмысленный объект; длинные M-вопросы обрезались по max_tokens → 4000 + валидация (?)/длина/overlap
- [x] 2.5 Filler без лексики меток: `filler_v2.safe_pools(blocklist)` — слова меток/отсутствующих тем/раздела фильтруются из словарей; в воде нет чисел
- [=] 2.6 Картинки/multimodal в v2 не используются (в v1 остались схемы legacy); DOCX — вне рамок (решение PDF-only)
- [=] 2.7 XLSX: точечные по строке + агрегации (A); режим `tool_pandas` — заархивировано (корпус PDF-only, 12.03.2026)
- [x] 2.8 Коммит фазы 2; автопроверка `tools/verify_v2.py` — 8/8 OK, 58 unit-тестов — OK; live: `check_answerable` на L02+L32 — 0 FAIL (фикс: PDF обрывает длинные числа по строке «900\n000 000» — склейка в чекере); M-абзацы без расчётных значений (multi-hop не редуцируется в single-hop)
- [x] 2.9 Прогон R2 (смоук корпуса v2) — R2v2 = run_20261105_164924 ✔ (full=1.000, vector=0.875, hybrid=0.8125, 0 wrong; провалы — табличный чанк L32@0.50, ch=0). A/A-повтор (170021, без `--rephrased`) зафиксировал судейский шум 3/16 вердиктов → фикс промпта судьи + re-оценка
- [x] 2026-11-09: **баг «тихого» `--rephrased`**: main.py применял перефразы к своей копии БД, а `run()` вызывал `load_db()` и перечитывал оригиналы с диска → 170021 и 124723 оба были A/A-повторами 164924. Фикс: `run(..., db=db)`; main.py сохраняет `_orig_question` и передаёт db; **`_verify_rephrased()`** после прогона сверяет jsonl с БД и дописывает в run_meta `rephrased_verified` (ok/MISMATCH) + счётчики — «тихий повтор» теперь виден. Регресс: `tests/test_rephrased_db.py` (2 теста). 124723 помечен MISMATCH в run_meta.
- [x] 2.10 Прогоны v2 (09.11): R2v2r=131941 ✔ (reph ok), R3v2=132438 ✔ (full=1.000, RAG≈0.67–0.70), R4v2=133656 ✔ (Δ перефраз ≈ 0), R5v2=135403 ✔ (setting=off, vector=0.7031). Выводы: retrieval-cliff ≥64k, hub-chunk коллапс, N-отказ 16/16 — RUNS.md «Ключевые выводы v2», README «Ключевые результаты». **Следующие прогоны: R6v2 (честный vector vs hybrid), R7v2/R8v2 (реранкер 4B), F-v2 (repeats=3)**
- [x] 2026-11-09: **баг payload `hybrid`**: `/query/doc` принимает поле `hybrid`, но харнесс не слал его — при серверном ENABLE_RAG_HYBRID_SEARCH=on «rag_vector» молча шёл hybrid-веткой (прогоны 164924/170021/124723/131941/132438/133656: vector==hybrid одним запросом). До фикса все v2-сравнения vector↔hybrid недействительны (audit_note в run_meta затронутых). Фикс: явный `hybrid` в payload (`retrieval_query_doc(hybrid=...)`), run_meta.`rag_payload_hybrid`, preflight-предупреждение для rag_hybrid при setting=off, регресс `tests/test_hybrid_payload.py` (2 теста). Настоящий vector-прогон v2 — только R5v2 (setting=off)

## Фаза 3 — верность пайплайна
- [x] 3.0 `retrieval_query_doc`: только collection_name + query (экзогенные настройки); preflight сверяет режим vs серверный конфиг
- [x] 3.1 `tools/find_max_context.py`: бинарный поиск max-промпта при c=1/2/4, TTFT → `limits.json`
- [ ] 3.2 Режимы: `harness_*` (переименование), `vector_rerank`, `owui_native_full`, `owui_native_rag`, `tool_pandas`
- [x] 3.3 `tools/grid_planner.py` (next/status/run/done по RUNS.md) + `tools/config_check.py` + `tools/run_configs.json` (сверка base+overrides с живым конфигом OpenWebUI) — сделано раньше плана, т.к. RUNS.md их использует
- [x] 3.4 Диагностические поля: `context_hit`, `ctx_tokens`, `n_chunks`, `chunk_positions`, `prompt_tokens`
- [=] 3.5 Коммит фазы 3 — код в рабочих коммитах (см. git log); отдельный фаза-коммит не делался
- [x] 3.6 find_max_context: t_limit_tokens=295875 (проб на ~197k prompt_tokens прошёл; chars_per_token отклонён — синтетика)
- [!] 3.7 Прогон R4 (owui_native_* vs harness_*)

## Фаза 4 — статистика
- [x] 4.1 `main.py --repeats N` (дефолт 3), temperature=0 (+1 прогон 0.3)
- [x] 4.2 `evaluation/stats.py`: CI Уилсона, McNemar (точный p), парный bootstrap; `pairwise_modes` печатается в evaluate при ≥2 режимах; тесты
- [ ] 4.3 Ячейки длина×категория×режим; оценка T
- [ ] 4.4 p50/p95 латентности, prompt_tokens, error/timeout при c=1/2/4
- [=] 4.5 Коммит фазы 4 — код в рабочих коммитах (см. git log); остаток: 4.3/4.4
- [x] 4.6 Прогон F2 FINAL (repeats=3, c=2): full=1.000 / hybrid=1.000 (90+90 строк, 0 провалов)

## Фаза 5 — отчёт для архитектора
- [x] 5.1 Резюме-политика + 3 числа с ДИ
- [ ] 5.2 correct vs длина (токены), панели по категориям, отметка T_limit
- [x] 5.3 Таблица accuracy_all / answered_rate / acc_given_answered
- [x] 5.4 Разбор провалов: context_hit=0 vs ошибки генерации
- [x] 5.5 `report/grid_report.py`: кросс-ран отчёт по сетке (по run_meta.owui_retrieval_config) — таблица grid_summary.csv + HTML; проверен на псевдо-сетке из selftest
- [ ] 5.6 Раздел «Таблицы и агрегации»: vs tool_pandas
- [x] 5.7 Шапка: конфиг OpenWebUI, версия, git sha, seed, дата
- [=] 5.8 Коммит фазы 5 — код в рабочих коммитах; остаток: 5.2/5.6

## Фаза 6 — внедрение (после данных)
- [ ] 6.1 Ветка: проверка per-file `context="full"` в коде 0.11.4
- [ ] 6.2 Filter Function (inlet) как отдельный модуль + инструкция
- [ ] 6.3 Коммит фазы 6
