"""Runner: PDF -> PNG -> (аугментации) -> Nemotron/Qwen -> results.jsonl.

Для каждого PDF и каждого DPI из матрицы (dpis, напр. [100, 150, 200, 300]):
1. Render в PNG (render.py, dpi из матрицы)
2. Для каждого варианта аугментации из --augment (A3):
   none | scan_l1..l3 | jpeg30/gauss12/... (полная матрица деградации)
3. Для каждой страницы и модели:
   a. Nemotron (TASK_PROMPT) -> parse <predict_*> -> markdown -> compression_check
   b. Qwen3.8 (FALLBACK_PROMPT) -> markdown
   c. Если compression_check.bad_render -> помечаем (fallback в production)
4. Результаты в results.jsonl (каждая строка помечена полями "dpi" и
   "aug" — матрица раскладывается в evaluate/report по dpi и aug).

Аугментации детерминированы: seed = (file_id, page, dpi, aug) — см.
vision_bench/augment.py. Повторный прогон даёт те же картинки.

Отказоустойчивость (resume):
  * каждая запись пишется в results.jsonl СРАЗУ (append + close) —
    каждая запись сама себе чекпоинт;
  * --resume <run_dir> продолжает прерванный прогон: задачи, у которых
    уже есть успешная запись (model, file_id, page, dpi, aug),
    пропускаются; ошибочные/таймауты ретраятся (или сохраняются как
    финальные с --resume-keep-errors); параметры DPI/augment берутся
    из run_meta.json прерванного прогона, записи дописываются в тот же
    results.jsonl.
"""
from __future__ import annotations
import hashlib
import json, logging, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from vision_bench import config
from vision_bench import client_vision
from vision_bench import augment
from vision_bench import compression_check
from vision_bench import parse_nemotron
from vision_bench import render
from vision_bench import triple_pass

log = logging.getLogger("vision_bench.runner")

# Порядок рук сравнения (M10): single pass, triple pass, fallback-модель.
MODEL_ORDER = ("nemotron", "nemotron_triple", "qwen")


def default_models() -> tuple:
    """Активные руки: nemotron_triple включается флагом VISION_NEMOTRON_TRIPLE."""
    out = []
    for m in MODEL_ORDER:
        if m == "nemotron_triple" and not config.NEMOTRON_TRIPLE_ENABLED:
            continue
        out.append(m)
    return tuple(out)


def load_questions_db(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def questions_for_page(questions: list, page_idx: int) -> list:
    """Вопросы, актуальные для страницы page_idx (1-based).

    Вопрос без поля "page" относится ко всему файлу (корпус v3: все факты
    на одной странице) и проверяется на каждой странице. Вопрос с
    "page": N привязан к конкретной странице (реальные многостраничные
    документы, напр. выписка: факты шапки — только стр. 1).
    """
    return [q for q in questions if q.get("page") in (None, page_idx)]


# --- G4: версионирование корпуса (sha256) -----------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def versioning_meta(files: list, questions_db: dict,
                    db_path: Path = None) -> dict:
    """G4: отпечаток корпуса для run_meta.json — sha256 каждого PDF
    из списка files + sha256 БД вопросов (+ флаг M11-нормализации,
    влияющий на оценку). Прогон воспроизводим, если отпечатки совпали.
    """
    out = {"homoglyph_norm": config.HOMOGLYPH_NORM}
    docs_dir = config.BASE_DIR / "ground_truth" / "vision_docs"
    corpus = {}
    for fid in files:
        entry = questions_db.get(fid) or {}
        fname = entry.get("file")
        if not fname:
            continue
        p = docs_dir / fname
        corpus[fid] = _sha256_file(p) if p.exists() else "MISSING"
    out["corpus_sha256"] = corpus
    if db_path is not None and Path(db_path).exists():
        out["questions_db_sha256"] = _sha256_file(Path(db_path))
    return out


def check_versioning(meta: dict, questions_db: dict,
                     db_path: Path = None) -> None:
    """При resume: предупредить, если корпус/БД изменились со времени
    старта прогона (сравнение с run_meta). Не прерывает прогон."""
    if not (meta.get("corpus_sha256") or meta.get("questions_db_sha256")):
        return  # старый прогон без версионирования
    current = versioning_meta(meta.get("files") or [], questions_db, db_path)
    if meta.get("questions_db_sha256") != current.get("questions_db_sha256"):
        log.warning("G4: questions.db.json изменился с начала прогона "
                    "(sha256 %s -> %s) — оценка старых записей может "
                    "быть несопоставима",
                    (meta.get("questions_db_sha256") or "")[:12],
                    (current.get("questions_db_sha256") or "")[:12])
    for fid, old in (meta.get("corpus_sha256") or {}).items():
        new = current.get("corpus_sha256", {}).get(fid)
        if new and old != new:
            log.warning("G4: PDF %s изменился с начала прогона", fid)


def resolve_dpis(dpis_arg) -> list:
    """--dpis CLI -> список DPI (без дублей, порядок сохранён).

    None/пусто -> config.DEFAULT_DPIS (VISION_DPIS из .env, по умолчанию
    [VISION_DPI]) — обратная совместимость со старыми прогонами.
    """
    if not dpis_arg:
        return list(config.DEFAULT_DPIS)
    out = []
    for d in dpis_arg:
        d = int(d)
        if d <= 0:
            raise ValueError(f"DPI должен быть положительным числом: {d}")
        if d not in out:
            out.append(d)
    return out


def _record_key(rec: dict) -> tuple:
    """Ключ задачи (model, file_id, page, dpi, aug) — единица resume."""
    return (rec["model"], rec["file_id"], rec["page"],
            rec.get("dpi"), rec.get("aug", "none"))


def _load_done_keys(jsonl: Path) -> tuple:
    """Читает results.jsonl -> (done_keys_ok, keys_with_error).

    done_keys_ok — задачи с успешной записью (status=ok, для resume-скипа);
    keys_with_error — задачи с error/timeout (ретраятся по умолчанию).
    """
    done, failed = set(), set()
    if not jsonl.exists():
        return done, failed
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # недописанная строка
        if rec.get("status") == "ok":
            done.add(_record_key(rec))
        else:
            failed.add(_record_key(rec))
    return done, failed


def _process_one(fid: str, page_idx: int, png_bytes: bytes, questions: list,
                 dpi: int, aug: str, model: str) -> dict:
    """Один вызов модели для одной страницы -> запись results.jsonl.

    Задача гранулярности (model × file × page × dpi × aug): при resume
    доканчиваются именно отсутствующие ключи, а не страницы целиком.
    """
    if model == "nemotron_triple":
        # M10: triple pass — fullpage + detection + Table/Chart crops.
        res = triple_pass.parse_page_triple(png_bytes)
        md = parse_nemotron.parse_nemotron_output(res.get("answer", ""))
        comp = compression_check.check_text(md)
        return {
            "file_id": fid, "page": page_idx, "model": "nemotron_triple",
            "dpi": dpi, "aug": aug,
            "status": res["status"], "answer": md,
            "raw_answer": res.get("answer", ""),
            "latency_ms": round(res["latency_ms"], 1),
            "tokens_in": res.get("tokens_in"),
            "tokens_out": res.get("tokens_out"),
            "max_tokens": None, "truncated": False,
            "http": res.get("http"),
            "compression_ratio": round(comp.ratio, 3),
            "compression_category": comp.category,
            "bad_render": comp.category in ("suspicious", "strong"),
            "triple": res.get("triple"),
            "questions": [q["question_id"] for q in questions],
        }
    if model == "nemotron":
        res = client_vision.ask_nemotron(png_bytes)
        md = parse_nemotron.parse_nemotron_output(res.get("answer", ""))
        comp = compression_check.check_text(md)
        bad_render = comp.category in ("suspicious", "strong")
        # M4: обрезать ли вывод — отдельный флаг, чтобы «не хватило окна» не
        # смешивалось с ошибкой модели в evaluate.
        to, mt = res.get("tokens_out"), res.get("max_tokens")
        return {
            "file_id": fid, "page": page_idx, "model": "nemotron",
            "dpi": dpi, "aug": aug,
            "status": res["status"], "answer": md,
            "raw_answer": res.get("answer", ""),
            "latency_ms": round(res["latency_ms"], 1),
            "tokens_in": res.get("tokens_in"),
            "tokens_out": to,
            "max_tokens": mt,
            "truncated": bool(to is not None and mt and to >= mt),
            "http": res.get("http"),
            "compression_ratio": round(comp.ratio, 3),
            "compression_category": comp.category,
            "bad_render": bad_render,
            "questions": [q["question_id"] for q in questions],
        }
    res = client_vision.ask_qwen(png_bytes)
    # M8: compression_check теперь СИММЕТРИЧНО для обеих моделей — страницы
    # с подозрительным выводом Qwen тоже помечаются bad_render (раньше всегда
    # None: мусор Qwen всегда карался, а у Nemotron был шанс на исключение).
    md_q = res.get("answer", "") or ""
    comp_q = compression_check.check_text(md_q)
    to, mt = res.get("tokens_out"), res.get("max_tokens")
    return {
        "file_id": fid, "page": page_idx, "model": "qwen",
        "dpi": dpi, "aug": aug,
        "status": res["status"], "answer": res.get("answer", ""),
        "raw_answer": res.get("answer", ""),
        "latency_ms": round(res["latency_ms"], 1),
        "tokens_in": res.get("tokens_in"),
        "tokens_out": to,
        "max_tokens": mt,
        "truncated": bool(to is not None and mt and to >= mt),
        "http": res.get("http"),
        "compression_ratio": round(comp_q.ratio, 3),
        "compression_category": comp_q.category,
        "bad_render": comp_q.category in ("suspicious", "strong"),
        "questions": [q["question_id"] for q in questions],
    }


def run(files: list, questions_db: dict, workers: int = 2, out_dir: Path = None,
        max_pages: int = None, dpis: list = None, augment_mode: str = "none",
        resume_dir: Path = None, keep_errors: bool = False,
        models: tuple = None, db_path: Path = None) -> Path:
    # --- Resume: параметры прогона берём из run_meta.json прерванного прогона
    if resume_dir is not None:
        run_dir = Path(resume_dir)
        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        check_versioning(meta, questions_db, db_path)  # G4
        if dpis and list(dpis) != list(meta.get("dpis") or []):
            log.warning("resume: --dpis %s игнорируется, в run_meta: %s",
                        dpis, meta.get("dpis"))
        if augment_mode != "none" and augment_mode != meta.get("augment"):
            log.warning("resume: --augment %s игнорируется, в run_meta: %s",
                        augment_mode, meta.get("augment"))
        dpis = meta.get("dpis") or resolve_dpis(dpis)
        augment_mode = meta.get("augment", "none")
        aug_specs = meta.get("aug_specs") or augment.variants_for_mode(augment_mode)
        files = meta.get("files") or files
        max_pages = meta.get("max_pages")
        # Модели resume: без явного --models продолжаем ТЕ ЖЕ руки, что в
        # meta (старые прогоны не внезапно не получают третью руку). Явно
        # переданные руки объединяются с руками прогона (можно добить
        # nemotron_triple к частичному прогону).
        meta_models = meta.get("models")
        if models:
            models = tuple(m for m in MODEL_ORDER
                           if m in set(meta_models or ()) | set(models))
        elif meta_models:
            models = tuple(m for m in MODEL_ORDER if m in meta_models)
        else:
            models = default_models()
        done_keys, failed_keys = _load_done_keys(run_dir / "results.jsonl")
        if keep_errors:
            done_keys |= failed_keys  # ошибочные записи считаем финальными
        n_before = len(done_keys)
        log.info(f"RESUME {run_dir.name}: готово {n_before} записей, "
                 f"ошибок на ретрай: {len(failed_keys) if not keep_errors else 0}")
        jsonl = run_dir / "results.jsonl"
    else:
        models = tuple(models) if models else default_models()
        dpis = resolve_dpis(dpis)
        aug_specs = augment.variants_for_mode(augment_mode)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = (out_dir or config.RESULTS_DIR) / f"run_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)
        jsonl = run_dir / "results.jsonl"
        done_keys = set()
        n_before = 0
        import config as root_config
        meta = {
            "run_id": run_dir.name, "ts": ts, "files": files,
            "dpi": config.PDF_DPI, "dpis": dpis,
            "augment": augment_mode, "aug_specs": aug_specs,
            "render_workers": config.RENDER_WORKERS,
            "models": list(models),
            "nemotron_model": config.NEMOTRON_MODEL,
            "qwen_model": root_config.LLM,
            "compression_suspect": config.COMPRESSION_SUSPECT,
            "compression_strong": config.COMPRESSION_STRONG,
            "vision_timeout_s": config.VISION_TIMEOUT_S,
            "max_pages": max_pages,
            # M2/M3: лимиты вывода (раздельные) — для воспроизводимости
            "nemotron_max_tokens": config.NEMOTRON_MAX_TOKENS,
            "qwen_max_tokens": config.QWEN_MAX_TOKENS,
            # M10: настройки triple pass
            "nemotron_triple_enabled": config.NEMOTRON_TRIPLE_ENABLED,
            "nemotron_tp_fullpage": config.NEMOTRON_TP_FULLPAGE_SETTINGS,
            "nemotron_tp_detect": config.NEMOTRON_TP_DETECT_SETTINGS,
            "nemotron_tp_crop": config.NEMOTRON_TP_CROP_SETTINGS,
        }
        # G4: отпечаток корпуса (sha256 PDF + БД вопросов) — воспроизводимость
        meta.update(versioning_meta(files, questions_db, db_path))
        (run_dir / "run_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    total = 0
    done = n_before  # счётчик продолжается с места остановки
    lock = threading.Lock()

    def save(rec: dict):
        nonlocal done
        with lock:
            with open(jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done += 1
            aug_tag = "" if rec.get("aug", "none") == "none" else f" {rec['aug']}"
            log.info(f"[{done}/{total}] {rec['file_id']} p{rec['page']} "
                     f"dpi{rec['dpi']}{aug_tag} {rec['model']} -> "
                     f"{rec['status']} {rec['latency_ms']:.0f} ms")

    for fid in files:
        entry = questions_db[fid]
        pdf_path = config.BASE_DIR / "ground_truth" / "vision_docs" / entry["file"]
        if not pdf_path.exists():
            log.error(f"PDF not found: {pdf_path}")
            continue
        log.info(f"=== {fid}: {entry['n_pages']} pages, dpi={dpis}, "
                 f"augment={augment_mode} ({len(aug_specs)} вариантов) ===")
        pdf_bytes = pdf_path.read_bytes()
        for dpi in dpis:
            log.info(f"  rendering {fid} @ {dpi} DPI...")
            t0 = time.time()
            pages = list(render.render_pdf_streaming(pdf_bytes, dpi=dpi))
            log.info(f"  rendered {len(pages)} pages in {(time.time()-t0)*1000:.0f} ms")
            pages_dir = run_dir / f"pages_{fid}_dpi{dpi}"
            pages_dir.mkdir(exist_ok=True)
            kept = []
            for idx, png in pages:
                if max_pages is not None and idx > max_pages:
                    continue
                # при resume не перезаписываем уже сохранённые PNG
                (pages_dir / f"page_{idx}.png").write_bytes(png)
                kept.append((idx, png))
            total += len(kept) * len(models) * len(aug_specs)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = []
                for idx, png in kept:
                    questions = questions_for_page(entry["questions"], idx)
                    for aug in aug_specs:
                        # Аугментация (детерминированно по seed); "none" — как есть
                        png_aug = png if aug == "none" else augment.apply_png(
                            png, aug, seed=(fid, idx, dpi, aug))
                        for model in models:
                            if (model, fid, idx, dpi, aug) in done_keys:
                                continue  # уже есть успешная запись — skip
                            futs.append(ex.submit(
                                _process_one, fid, idx, png_aug, questions,
                                dpi, aug, model))
                for fut in as_completed(futs):
                    try:
                        save(fut.result())
                    except Exception as e:
                        log.exception(f"page processing failed: {e}")
    log.info(f"Done: {jsonl}")
    return run_dir


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Vision-bench runner")
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--db", default=str(config.BASE_DIR / "ground_truth" /
                                         "vision_questions.db.json"))
    ap.add_argument("--pages", type=int, default=None,
                    help="только первые N страниц (smoke-прогон)")
    ap.add_argument("--dpis", nargs="*", type=int, default=None,
                    help="матрица DPI (напр. --dpis 100 150 200 300); "
                         "дефолт — VISION_DPIS из .env, иначе VISION_DPI")
    ap.add_argument("--augment", default=config.DEFAULT_AUGMENT,
                    choices=("none", "scan", "all"),
                    help="оси деградации: none | scan (пресеты scan_l1..l3) | "
                         "all (полная матрица аугментаций)")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR",
                    help="продолжить прерванный прогон: пропустить задачи "
                         "с успешной записью, ошибки/таймауты ретраить; "
                         "параметры (DPI/augment/files) — из run_meta.json")
    ap.add_argument("--resume-keep-errors", action="store_true",
                    help="вместе с --resume: не ретраить ошибочные записи, "
                         "считать их финальными")
    args = ap.parse_args()
    questions_db = load_questions_db(Path(args.db))
    if args.resume:
        run(None, questions_db, workers=args.workers,
            resume_dir=Path(args.resume), keep_errors=args.resume_keep_errors,
            db_path=Path(args.db))
    else:
        files = args.files or list(questions_db.keys())
        run(files, questions_db, workers=args.workers, max_pages=args.pages,
            dpis=args.dpis, augment_mode=args.augment, db_path=Path(args.db))


if __name__ == "__main__":
    main()
