"""Импорт внешнего сабсета ParseBench (llamaindex/ParseBench, Hugging Face).

Скачивает небольшой стратифицированный сабсет страниц (поровну text / table /
chart / image-layout, суммарно ~50-80 страниц) и конвертирует эталонные факты
в формат vision_questions.db.json (с полями "page" и "category").
PDF-файлы складываются в ground_truth/vision_docs/ext_bench/.

Запуск:
  python -m vision_bench.import_benchmark --dry-run      # план без скачивания PDF
  python -m vision_bench.import_benchmark                # 15 страниц x 4 категории = 60
  python -m vision_bench.import_benchmark --per-category 10 --facts-per-page 3

Маппинг категорий ParseBench -> vision_bench:
  chart.jsonl  (chart_data_point)        -> chart
  table.jsonl  (expected_markdown, HTML) -> table (числовые ячейки эталона)
  text_content.jsonl  (bag_of_sentence)  -> text
  text_formatting.jsonl (is_title)       -> text
  layout.jsonl  (блоки макета)           -> image (инфографика/нетекстовые блоки)

Схема строки ParseBench (проверено 12.2026):
  {"pdf": "docs/<group>/<name>_p<N>.pdf", "category": ..., "id": ...,
   "type": "chart_data_point|expected_markdown|missing_sentence_percent|
            is_title|layout",
   "rule": "<json>", "page": int|null, "expected_markdown": str|null}

Файл страницы берётся из поля "pdf" репозитория (постраничные PDF);
страница факта — из поля "page" или суффикса "_p<N>"/"_page<N>" имени.
Вопрос без страницы проверяется на каждой странице файла (семантика
questions_for_page).

СЕТЬ: huggingface.co. Любая ошибка сети -> SystemExit с кратким сообщением.
"""
from __future__ import annotations

import hashlib
import html as html_mod
import json
import random
import re
import sys
import urllib.parse
from pathlib import Path

import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision_bench import config
from vision_bench.evaluation.exact_match import parse_number

HF_BASE = "https://huggingface.co/datasets/llamaindex/ParseBench/resolve/main"
DOCS_DIR = config.BASE_DIR / "ground_truth" / "vision_docs"
EXT_DIR = DOCS_DIR / "ext_bench"
QUESTIONS_DB = config.BASE_DIR / "ground_truth" / "vision_questions.db.json"

# (файл сабсета, наша категория). Порядок = порядок стриминга;
# text_content.jsonl (55 МБ) последний — early stop почти всегда сработает раньше.
SUBSETS = (
    ("chart.jsonl", "chart"),
    ("table.jsonl", "table"),
    ("text_content.jsonl", "text"),
    ("text_formatting.jsonl", "text"),
    ("layout.jsonl", "image"),
)

OVERSAMPLE = 4  # кандидатов на категорию собираем в 4 раза больше (для выборки)
SPEC_PREFIX = "EXT-"


def _download_subset(name: str, timeout: float = 60.0) -> requests.Response:
    """Стриминговый GET jsonl-файла. Сетевая ошибка -> SystemExit."""
    url = f"{HF_BASE}/{name}"
    try:
        r = requests.get(url, timeout=timeout, stream=True)
        r.raise_for_status()
        return r
    except requests.RequestException as e:
        raise SystemExit(
            f"СЕТЕВАЯ ОШИБКА при скачивании {name}: {type(e).__name__}: {e}")


def _iter_subset(name: str):
    """Итератор строк jsonl (стриминг, без загрузки файла в память)."""
    r = _download_subset(name)
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def _page_from_pdf(pdf_path: str):
    """Номер страницы из имени 'docs/..._p101.pdf' / '..._page1.pdf' (или None)."""
    m = re.search(r"_p(?:age)?(\d+)\.pdf$", pdf_path or "")
    return int(m.group(1)) if m else None


def _q_type(value: str) -> str:
    """numeric, если значение парсится как число, иначе text."""
    try:
        parse_number(value)
        return "numeric"
    except ValueError:
        return "text"


def _html_cells(expected_markdown: str, limit: int = 8) -> list:
    """Числовые ячейки эталонной HTML-таблицы (факты для категории table).

    Per-cell value в ParseBench отсутствуют (все строки — expected_markdown),
    поэтому табличными фактами служат реальные значения ячеек эталона:
    их наличие в извлечённом Markdown — детерминированная проверка.
    """
    cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", expected_markdown or "",
                       flags=re.S | re.I)
    out = []
    for c in cells:
        text = html_mod.unescape(re.sub(r"<[^>]+>", "", c)).strip()
        if not text or len(text) > 15:
            continue
        if not re.fullmatch(r"[-+]?[\d\s\u00a0.,%$€£]+", text):
            continue
        try:
            parse_number(text)
        except ValueError:
            continue
        out.append(text)
        if len(out) >= limit:
            break
    return out


def _row_facts(row: dict) -> list:
    """Строка ParseBench -> кандидаты фактов [{expected, q_type, hint}].

    Чистая функция (без сети) — покрыта юнит-тестами.
    """
    rtype = row.get("type", "")
    try:
        rule = json.loads(row.get("rule") or "{}")
        if not isinstance(rule, dict):
            rule = {}
    except (json.JSONDecodeError, TypeError):
        rule = {}
    facts = []

    def add(value, hint):
        value = str(value).strip()
        if value:
            facts.append({"expected": value, "q_type": _q_type(value),
                          "hint": hint})

    if rtype == "chart_data_point" and rule.get("value") not in (None, ""):
        labels = [str(x) for x in rule.get("labels", [])]
        hint = "значение для " + " / ".join(labels) if labels else "значение"
        add(rule["value"], hint)
    elif rtype == "missing_sentence_percent":
        for sent in (rule.get("bag_of_sentence") or {}):
            if sent and len(str(sent)) > 3:
                facts.append({"expected": str(sent).strip(), "q_type": "text",
                              "hint": "предложение текста страницы"})
    elif rtype == "is_title" and rule.get("text"):
        add(rule["text"], "заголовок")
    elif rtype == "layout":
        content = rule.get("content") or {}
        if content.get("text"):
            add(content["text"], f"текст блока макета ({rule.get('canonical_class', '')})".strip())
    elif rtype == "expected_markdown":
        # Таблицы (категория table): числовые ячейки эталонной HTML-таблицы
        for cell in _html_cells(row.get("expected_markdown") or ""):
            add(cell, "значение ячейки таблицы")
    # Дженерик: любой тип с rule.value
    if not facts and rule.get("value") not in (None, ""):
        add(rule["value"], "значение")
    return facts


def collect_candidates(per_category: int, facts_per_page: int) -> dict:
    """Стриминговый сбор кандидатов-страниц по категориям.

    Возвращает {category: {pdf_path: {"page": int|None, "facts": [...]}}}
    (кандидатов в OVERSAMPLE раз больше нужного — для стратифицированной
    выборки). Early stop: сабсет перестаём читать, когда кандидатов хватает.
    """
    buckets = {cat: {} for _, cat in SUBSETS}
    for name, cat in SUBSETS:
        bucket = buckets[cat]
        limit = per_category * OVERSAMPLE
        for row in _iter_subset(name):
            if len(bucket) >= limit:
                break
            facts = _row_facts(row)
            pdf = row.get("pdf") or ""
            if not facts or not pdf:
                continue
            e = bucket.get(pdf)
            if e is None:
                if len(bucket) >= limit:
                    break
                e = bucket[pdf] = {
                    "page": row.get("page") or _page_from_pdf(pdf),
                    "facts": [],
                }
            if len(e["facts"]) < facts_per_page:
                e["facts"].extend(facts[: facts_per_page - len(e["facts"])])
    return buckets


def select_pages(buckets: dict, per_category: int, seed: int = 42) -> dict:
    """Стратифицированная выборка: per_category страниц на категорию.

    Детерминирована при фиксированном seed (юнит-тест).
    Возвращает {category: [pdf_path, ...]}.
    """
    rng = random.Random(seed)
    selected = {}
    for cat, bucket in buckets.items():
        pdfs = sorted(k for k, v in bucket.items() if v["facts"])
        rng.shuffle(pdfs)
        selected[cat] = pdfs[:per_category]
    return selected


def _download_pdf(pdf_path: str, dest: Path, timeout: float = 120.0):
    """Скачивание постраничного PDF репозитория в ext_bench."""
    url = f"{HF_BASE}/{urllib.parse.quote(pdf_path)}"
    try:
        with requests.get(url, timeout=timeout, stream=True) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 16):
                    if chunk:
                        f.write(chunk)
            tmp.replace(dest)
    except requests.RequestException as e:
        raise SystemExit(
            f"СЕТЕВАЯ ОШИБКА при скачивании {pdf_path}: {type(e).__name__}: {e}")


def _pdf_page_count(pdf: Path) -> int:
    """Число страниц скачанного PDF (pypdf; при ошибке — 1)."""
    try:
        import pypdf
        return len(pypdf.PdfReader(str(pdf)).pages)
    except Exception:
        return 1


def _spec_id(pdf_path: str) -> str:
    return SPEC_PREFIX + hashlib.sha1(pdf_path.encode("utf-8")).hexdigest()[:8]


def import_subset(per_category: int = 15, facts_per_page: int = 3,
                  seed: int = 42, dry_run: bool = False,
                  out_dir: Path = None, db_path: Path = None,
                  timeout: float = 120.0) -> dict:
    """Полный импорт: сбор -> выборка -> скачивание PDF -> merge в БД.

    Возвращает собранную БД (dict). Реимпорт заменяет предыдущие EXT-*
    записи, прочие (V3-*, STMT-*) не трогает.
    """
    out_dir = Path(out_dir) if out_dir else EXT_DIR
    db_path = Path(db_path) if db_path else QUESTIONS_DB

    print(f"Сбор кандидатов ParseBench "
          f"({per_category} стр. x {len(SUBSETS)} групп, "
          f"facts_per_page={facts_per_page})...")
    buckets = collect_candidates(per_category, facts_per_page)
    for cat in ("text", "table", "chart", "image"):
        n = sum(1 for v in buckets.get(cat, {}).values() if v["facts"])
        print(f"  кандидатов [{cat}]: {n}")
    selected = select_pages(buckets, per_category, seed=seed)
    total_pages = sum(len(v) for v in selected.values())
    for cat, pdfs in selected.items():
        print(f"  выбрано [{cat}]: {len(pdfs)} страниц")
    print(f"Итого страниц в сабсете: {total_pages}")
    if total_pages == 0:
        raise SystemExit("Пустой сабсет — проверьте доступность ParseBench")

    if dry_run:
        print("--dry-run: PDF не скачиваются, БД не изменяется.")
        for cat, pdfs in selected.items():
            for pdf in pdfs[:3]:
                print(f"    [{cat}] {pdf}")
        return {}

    out_dir.mkdir(parents=True, exist_ok=True)
    db = json.loads(db_path.read_text(encoding="utf-8")) if db_path.exists() else {}
    # Реимпорт: предыдущие EXT-* записи заменяем
    for k in [k for k in db if k.startswith(SPEC_PREFIX)]:
        del db[k]

    n_facts = 0
    for cat, pdfs in selected.items():
        for pdf in pdfs:
            meta = buckets[cat][pdf]
            spec_id = _spec_id(pdf)
            dest = out_dir / f"{spec_id}.pdf"
            if not dest.exists():
                print(f"  скачивание [{cat}] {pdf} -> {dest.name}")
                _download_pdf(pdf, dest, timeout=timeout)
            questions = []
            for i, f in enumerate(meta["facts"], 1):
                q = {
                    "fact_id": f"{spec_id}-F{i}",
                    "question_id": f"{spec_id}-F{i}",
                    "q_type": f["q_type"],
                    "question": f"Извлечь из страницы: {f['hint']}",
                    "expected": f["expected"],
                    "category": cat,
                }
                if meta["page"] is not None:
                    q["page"] = meta["page"]
                questions.append(q)
            db[spec_id] = {
                "spec_id": spec_id,
                "file": f"ext_bench/{dest.name}",
                "file_type": "pdf",
                "n_pages": _pdf_page_count(dest),
                "source": f"ParseBench (llamaindex/ParseBench): {pdf}",
                "questions": questions,
            }
            n_facts += len(questions)

    db_path.write_text(json.dumps(db, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    print(f"Готово: {len(selected) and total_pages} страниц, {n_facts} фактов "
          f"-> {db_path} ({len(db)} файлов в БД)")
    return db


def main():
    import argparse
    ap = argparse.ArgumentParser(
        description="Импорт стратифицированного сабсета ParseBench")
    ap.add_argument("--per-category", type=int, default=15,
                    help="страниц на категорию (по умолчанию 15; 4 категории -> 60)")
    ap.add_argument("--facts-per-page", type=int, default=3,
                    help="фактов на страницу (по умолчанию 3)")
    ap.add_argument("--seed", type=int, default=42,
                    help="seed стратифицированной выборки")
    ap.add_argument("--dry-run", action="store_true",
                    help="только план (jsonl скачиваются, PDF — нет)")
    ap.add_argument("--out-dir", default=None,
                    help="куда класть PDF (по умолчанию ground_truth/vision_docs/ext_bench)")
    ap.add_argument("--db", default=None,
                    help="путь к vision_questions.db.json")
    ap.add_argument("--timeout", type=float, default=120.0,
                    help="таймаут одного скачивания, сек")
    args = ap.parse_args()
    import_subset(per_category=args.per_category,
                  facts_per_page=args.facts_per_page, seed=args.seed,
                  dry_run=args.dry_run, out_dir=args.out_dir, db_path=args.db,
                  timeout=args.timeout)


if __name__ == "__main__":
    main()
