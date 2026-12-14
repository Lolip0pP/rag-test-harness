"""Runner: PDF -> PNG -> Nemotron/Qwen -> results.jsonl.

Dlya kazhdogo PDF:
1. Render v PNG (render.py)
2. Dlya kazhdoj stranitsy:
   a. Nemotron (TASK_PROMPT) -> parse <predict_*> -> markdown -> compression_check
   b. Qwen3.8 (FALLBACK_PROMPT) -> markdown
   c. Esli compression_check.bad_render -> pomечаem (fallback v production)
3. Rezultaty v results.jsonl
"""
from __future__ import annotations
import json, logging, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from vision_bench import config
from vision_bench import client_vision
from vision_bench import compression_check
from vision_bench import parse_nemotron
from vision_bench import render

log = logging.getLogger("vision_bench.runner")

def load_questions_db(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))

def run(files: list, questions_db: dict, workers: int = 2, out_dir: Path = None) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (out_dir or config.RESULTS_DIR) / f"run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl = run_dir / "results.jsonl"
    import config as root_config
    meta = {
        "run_id": run_dir.name, "ts": ts, "files": files,
        "dpi": config.PDF_DPI, "render_workers": config.RENDER_WORKERS,
        "nemotron_model": config.NEMOTRON_MODEL, "qwen_model": root_config.LLM,
        "compression_suspect": config.COMPRESSION_SUSPECT,
        "compression_strong": config.COMPRESSION_STRONG,
        "vision_timeout_s": config.VISION_TIMEOUT_S,
    }
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    total = 0; done = 0; lock = threading.Lock()

    def save(rec: dict):
        nonlocal done
        with lock:
            with open(jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done += 1
            log.info(f"[{done}/{total}] {rec['file_id']} p{rec['page']} "
                     f"{rec['model']} -> {rec['status']} {rec['latency_ms']:.0f} ms")

    def process_page(fid: str, page_idx: int, png_bytes: bytes, questions: list):
        recs = []
        nem_res = client_vision.ask_nemotron(png_bytes)
        nem_md = parse_nemotron.parse_nemotron_output(nem_res.get("answer", ""))
        comp = compression_check.check_text(nem_md)
        bad_render = comp.category in ("suspicious", "strong")
        recs.append({
            "file_id": fid, "page": page_idx, "model": "nemotron",
            "status": nem_res["status"], "answer": nem_md,
            "raw_answer": nem_res.get("answer", ""),
            "latency_ms": round(nem_res["latency_ms"], 1),
            "tokens_in": nem_res.get("tokens_in"),
            "tokens_out": nem_res.get("tokens_out"),
            "http": nem_res.get("http"),
            "compression_ratio": round(comp.ratio, 3),
            "compression_category": comp.category,
            "bad_render": bad_render,
            "questions": [q["question_id"] for q in questions],
        })
        qwen_res = client_vision.ask_qwen(png_bytes)
        recs.append({
            "file_id": fid, "page": page_idx, "model": "qwen",
            "status": qwen_res["status"], "answer": qwen_res.get("answer", ""),
            "raw_answer": qwen_res.get("answer", ""),
            "latency_ms": round(qwen_res["latency_ms"], 1),
            "tokens_in": qwen_res.get("tokens_in"),
            "tokens_out": qwen_res.get("tokens_out"),
            "http": qwen_res.get("http"),
            "compression_ratio": None, "compression_category": None,
            "bad_render": None,
            "questions": [q["question_id"] for q in questions],
        })
        for rec in recs:
            save(rec)
        return recs

    for fid in files:
        entry = questions_db[fid]
        pdf_path = config.BASE_DIR / "ground_truth" / "vision_docs" / entry["file"]
        if not pdf_path.exists():
            log.error(f"PDF not found: {pdf_path}")
            continue
        log.info(f"=== {fid}: {entry['n_pages']} pages ===")
        pdf_bytes = pdf_path.read_bytes()
        log.info(f"  rendering {fid}...")
        t0 = time.time()
        pages = list(render.render_pdf_streaming(pdf_bytes))
        log.info(f"  rendered {len(pages)} pages in {(time.time()-t0)*1000:.0f} ms")
        pages_dir = run_dir / f"pages_{fid}"
        pages_dir.mkdir(exist_ok=True)
        for idx, png in pages:
            (pages_dir / f"page_{idx}.png").write_bytes(png)
        total += len(pages) * 2
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(process_page, fid, idx, png, entry["questions"]): (fid, idx)
                    for idx, png in pages}
            for fut in as_completed(futs):
                try:
                    fut.result()
                except Exception as e:
                    log.exception(f"page processing failed: {e}")
    log.info(f"Done: {jsonl}")
    return run_dir

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Vision-bench runner")
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--db", default=str(config.BASE_DIR / "ground_truth" / "vision_questions.db.json"))
    args = ap.parse_args()
    questions_db = load_questions_db(Path(args.db))
    files = args.files or list(questions_db.keys())
    run(files, questions_db, workers=args.workers)

if __name__ == "__main__":
    main()
