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

---

## Фаза 0 — починить измерение
- [ ] 0.1 `rubric.judge_avg`: `(j.get(k) or 0)`; composite не вызывается для строк не-`ok`; unit-тесты
- [ ] 0.2 Метрика `correct ∈ {0,1}` + исходы `correct/wrong/abstain/error/timeout/out_of_context`; `accuracy_all` (все не-correct = 0) + `answered_rate`, `acc_given_answered`, `abstain_rate`, `wrong_rate` с CI Уилсона
- [ ] 0.3 `summary_table`, графики 1/3/4, сводка — по `accuracy_all`; сверка знаменателя (файл×вопрос×режим) в логе
- [ ] 0.4 Токены по `data.content` реальным токенайзером (probe `/tokenize` → fallback); XLSX-экстраполяция удалена; `ctx_tokens`, `prompt_tokens` в запись
- [ ] 0.5 `ask()`: temperature=0, max_tokens, seed; без fallback на reasoning_content; `finish_reason` сохраняется
- [ ] 0.6 `CONTEXT_LIMIT_TOKENS` из `limits.json` (пишет 3.1), env — fallback
- [ ] 0.7 README синхронизирован; `BENCH_FILES` = все файлы; `INDEX_DELAY_S` удалён
- [ ] 0.8 Коммит фазы 0
- [!] 0.9 Прогон R0 (смоук): 2–3 файла, в т.ч. out_of_context — evaluate не падает

## Фаза 1 — валидность ground truth
- [ ] 1.1 XLSX: значения вместо формул; автопроверка `data_only=True`; формулы — только в XLSX-F1
- [ ] 1.2 `tools/check_answerable.py`: эталон в `data.content`, агрегации пересчитываются, `requires_full_scan`
- [ ] 1.3 DejaVuSans в репозитории + round-trip тест (pypdf, кириллица)
- [ ] 1.4 `exact_match`: итоговое число ответа / маркер «Ответ:»; отрицание; перечисление вариантов; тесты на 9/4/20
- [ ] 1.5 Судья: другая модель (JUDGE_MODEL ≠ LLM, preflight проверяет); вердикты correct/partial/wrong/abstain; судья видит документ; `tools/judge_audit.py` (50 пар + κ)
- [ ] 1.6 Коммит фазы 1
- [!] 1.7 Прогон R1 (смоук на пересобранном корпусе) + прогон `check_answerable`
- [!] 1.8 Ручная разметка 50 пар, κ ≥ 0.7

## Фаза 2 — корпус v2
- [ ] 2.1 Развёртка по длине (токены): 2k/8k/16k/32k/64k/96k/128k/192k, один тип документа
- [ ] 2.2 Глубина иглы {0.1, 0.5, 0.9}; факты в абзацах и таблицах (не одна сводная таблица)
- [ ] 2.3 Категории L/M/D/G/N (+A для XLSX), ≥8 вопросов на ячейку, 1 фактоид = 1 вопрос
- [ ] 2.4 Перефразирование вопросов другой моделью; замер лексического пересечения
- [ ] 2.5 Filler без лексики меток фактов (кроме D-дистракторов)
- [ ] 2.6 Картинки/multimodal удалены; DOCX-подмножество (python-docx)
- [ ] 2.7 XLSX: точечные по строке + агрегации (A); режим `tool_pandas`
- [ ] 2.8 Коммит фазы 2
- [!] 2.9 Прогон R2 (смоук корпуса v2)

## Фаза 3 — верность пайплайна
- [ ] 3.0 `retrieval_query_doc`: только collection_name + query (экзогенные настройки); preflight сверяет режим vs серверный конфиг
- [ ] 3.1 `tools/find_max_context.py`: бинарный поиск max-промпта при c=1/2/4, TTFT → `limits.json`
- [ ] 3.2 Режимы: `harness_*` (переименование), `vector_rerank`, `owui_native_full`, `owui_native_rag`, `tool_pandas`
- [ ] 3.3 `tools/grid_planner.py` + `tools/config_check.py` (чек-лист настроек перед прогоном)
- [ ] 3.4 Диагностические поля: `context_hit`, `ctx_tokens`, `n_chunks`, `chunk_positions`, `prompt_tokens`
- [ ] 3.5 Коммит фазы 3
- [!] 3.6 Прогон R3 (find_max_context) → limits.json
- [!] 3.7 Прогон R4 (owui_native_* vs harness_*)

## Фаза 4 — статистика
- [ ] 4.1 `main.py --repeats N` (дефолт 3), temperature=0 (+1 прогон 0.3)
- [ ] 4.2 `evaluation/stats.py`: CI Уилсона, McNemar, парный bootstrap; сравнение режимов по ДИ
- [ ] 4.3 Ячейки длина×категория×режим; оценка T
- [ ] 4.4 p50/p95 латентности, prompt_tokens, error/timeout при c=1/2/4
- [ ] 4.5 Коммит фазы 4
- [!] 4.6 Прогон FINAL (repeats=3, c=1/2/4)

## Фаза 5 — отчёт для архитектора
- [ ] 5.1 Резюме-политика + 3 числа с ДИ
- [ ] 5.2 correct vs длина (токены), панели по категориям, отметка T_limit
- [ ] 5.3 Таблица accuracy_all / answered_rate / acc_given_answered
- [ ] 5.4 Разбор провалов: context_hit=0 vs ошибки генерации
- [ ] 5.5 `report/grid_report.py`: кросс-ран тепловые карты сетки (по run_meta)
- [ ] 5.6 Раздел «Таблицы и агрегации»: vs tool_pandas
- [ ] 5.7 Шапка: конфиг OpenWebUI, версия, git sha, seed, дата
- [ ] 5.8 Коммит фазы 5

## Фаза 6 — внедрение (после данных)
- [ ] 6.1 Ветка: проверка per-file `context="full"` в коде 0.11.4
- [ ] 6.2 Filter Function (inlet) как отдельный модуль + инструкция
- [ ] 6.3 Коммит фазы 6
