"""Тесты triple pass (M10): геометрия, union, guarded merge, оркестрация.

Все тесты офлайн: генерация инжектится через callable `generate`.
"""
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from vision_bench import triple_pass as tp
from vision_bench.parse_nemotron import parse_nemotron_output


def _png_bytes(w=400, h=300, color=(255, 255, 255)) -> bytes:
    img = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _blk(x1, y1, body, x2, y2, cls) -> str:
    return (f"<x_{x1}><y_{y1}>{body}<x_{x2}><y_{y2}><class_{cls}>")


# --- парсинг блоков ---

def test_parse_blocks_fullpage_format():
    raw = (_blk("0.1", "0.05", "**Заголовок**", "0.9", "0.12", "Title")
           + "\n\n"
           + _blk("0.1", "0.2", "| a | b |", "0.9", "0.4", "Table"))
    blocks = tp.parse_blocks(raw)
    assert len(blocks) == 2
    assert blocks[0].cls == "Title"
    assert blocks[1].label == "table"
    assert blocks[1].body == "| a | b |"
    assert tp.region_blocks(raw)[0].cls == "Table"


def test_parse_blocks_detection_empty_body():
    """Detection-вывод: тело пустое, только bbox+класс."""
    raw = "<x_0.1><y_0.2><x_0.8><y_0.5><class_Table>"
    blocks = tp.parse_blocks(raw)
    assert len(blocks) == 1
    assert blocks[0].body == ""
    assert blocks[0].label == "table"


# --- геометрия ---

def test_model_bbox_to_image_norm_identity_for_normalized():
    """Нормализованные координаты остаются собой (model card: scale by image size)."""
    bbox = tp.model_bbox_to_image_norm((0.1, 0.2, 0.8, 0.9), 400, 300)
    assert bbox == pytest.approx((0.1, 0.2, 0.8, 0.9))


def test_model_bbox_to_image_norm_1000_frame():
    bbox = tp.model_bbox_to_image_norm((100, 200, 800, 900), 1000, 1000)
    assert bbox == pytest.approx((0.1, 0.2, 0.8, 0.9))


def test_model_bbox_to_image_norm_pixel_frame():
    bbox = tp.model_bbox_to_image_norm((1000, 600, 3000, 2400), 4000, 3000)
    assert bbox == pytest.approx((0.25, 0.2, 0.75, 0.8))


def test_crop_bbox_pixels_with_margin():
    px = tp.crop_bbox_pixels((0.0, 0.0, 1.0, 1.0), 400, 300,
                             margin_px=12, margin_ratio=0.04)
    # bbox = вся страница -> margin обрезается границами страницы
    assert px == (0, 0, 400, 300)
    px2 = tp.crop_bbox_pixels((0.25, 0.25, 0.75, 0.75), 400, 300,
                              margin_px=12, margin_ratio=0.04)
    # x: 100..300, mx=12+200*0.04=20 -> 80..321 (ceil+1)
    # y: 75..225, my=12+150*0.04=18 -> 57..244
    assert px2 == (80, 57, 321, 244)


def test_crop_bbox_pixels_tiny_region_without_margin():
    """Гард кропов <8px: нулевые margin + вырожденный bbox -> <8px."""
    px = tp.crop_bbox_pixels((0.5, 0.5, 0.501, 0.501), 100, 100,
                             margin_px=0, margin_ratio=0)
    assert (px[2] - px[0]) < 8 and (px[3] - px[1]) < 8


# --- union регионов ---

def _region(x1, y1, x2, y2, cls="Table"):
    return tp.Block(x1, y1, "", x2, y2, cls, _blk(str(x1), str(y1), "",
                                                  str(x2), str(y2), cls))


def test_union_dedups_overlapping_same_label():
    det = [_region(0.1, 0.1, 0.6, 0.6)]
    direct = [_region(0.11, 0.11, 0.59, 0.59)]  # IoU ~1 -> дубликат
    union = tp.select_union_regions(det, direct)
    assert len(union) == 1


def test_union_adds_new_direct_region():
    det = [_region(0.1, 0.1, 0.6, 0.6)]
    direct = [_region(0.7, 0.7, 0.95, 0.95)]  # не пересекается
    union = tp.select_union_regions(det, direct)
    assert len(union) == 2


def test_union_drops_overlapping_addition():
    det = [_region(0.1, 0.1, 0.6, 0.6)]
    direct = [_region(0.15, 0.15, 0.6, 0.6)]  # IoU ~0.81 >= 0.5 -> дроп
    union = tp.select_union_regions(det, direct)
    assert len(union) == 1


# --- guarded merge ---

def test_merge_replaces_overlapping_table():
    raw = (_blk("0.05", "0.03", "**Заголовок**", "0.9", "0.1", "Title") + "\n\n"
           + _blk("0.1", "0.2", "| a | b |", "0.9", "0.5", "Table"))
    cand = [tp.Block(0.1, 0.2, "| a | b | c |", 0.9, 0.5, "Table", "")]
    merged = tp.merge_crops_guarded(raw, cand)
    assert "| a | b | c |" in merged
    assert "**Заголовок**" in merged  # остальное на месте


def test_merge_appends_new_region_in_reading_order():
    raw = _blk("0.05", "0.6", "текст внизу", "0.9", "0.7", "Text")
    cand = [tp.Block(0.1, 0.1, "| нов | табл |", 0.9, 0.4, "Table", "")]
    merged = tp.merge_crops_guarded(raw, cand)
    blocks = tp.parse_blocks(merged)
    assert len(blocks) == 2
    # новая таблица вставлена ПЕРЕД нижним текстом (reading order по y)
    assert blocks[0].label == "table"
    assert blocks[1].label == "text"


def test_merge_ignores_cross_class_overlap():
    raw = _blk("0.1", "0.2", "просто текст", "0.9", "0.5", "Text")
    cand = [tp.Block(0.1, 0.2, "| x |", 0.9, 0.5, "Table", "")]
    # IoU=1, но класс другой -> кандидата не вставляем (guarded)
    merged = tp.merge_crops_guarded(raw, cand)
    assert merged == raw


# --- оркестрация (offline, инжектный generate) ---

def test_parse_page_triple_end_to_end():
    """Fullpage + detection + crop -> crop-таблица замещает fullpage-таблицу."""
    fullpage = (_blk("0.05", "0.03", "**Тест**", "0.9", "0.1", "Title") + "\n\n"
                + _blk("0.1", "0.2", "| a |  |", "0.9", "0.5", "Table"))
    detection = "<x_0.1><y_0.2><x_0.9><y_0.5><class_Table>"
    crop_out = _blk("0.05", "0.1", "| a | 1 234 567 |", "0.95", "0.9", "Table")
    calls = []

    def gen(png, mime, prompt, *, temperature, repetition_penalty, max_tokens):
        calls.append({"mime": mime, "prompt": prompt})
        if prompt == tp.DETECT_PROMPT:
            res = detection
        elif mime == "image/jpeg":
            res = crop_out
        else:
            res = fullpage
        return {"status": "ok", "answer": res, "latency_ms": 10.0,
                "tokens_in": 10, "tokens_out": 10, "http": 200,
                "max_tokens": max_tokens}

    out = tp.parse_page_triple(_png_bytes(), generate=gen)
    assert out["status"] == "ok"
    # 3 запроса: fullpage (png) + detection (png) + 1 crop (jpeg)
    assert [c["mime"] for c in calls] == ["image/png", "image/png", "image/jpeg"]
    assert calls[1]["prompt"] == tp.DETECT_PROMPT
    assert out["triple"]["n_regions"] == 1
    assert out["triple"]["n_crops"] == 1
    assert out["latency_ms"] == 30.0
    assert out["tokens_in"] == 30
    # после merge: детализированная таблица от crop'а
    md = parse_nemotron_output(out["answer"])
    assert "| a | 1 234 567 |" in md
    assert "**Тест**" in md


def test_parse_page_triple_fullpage_error_short_circuits():
    def gen(png, mime, prompt, **kw):
        return {"status": "error", "answer": "", "latency_ms": 5.0,
                "tokens_in": 0, "tokens_out": 0, "http": 500}
    out = tp.parse_page_triple(_png_bytes(), generate=gen)
    assert out["status"] == "error"
    assert out["triple"]["n_crops"] == 0


def test_parse_page_triple_skips_tiny_crops(monkeypatch):
    """Кропы меньше 8px отбрасываются (margin=0 + микро-регион)."""
    from vision_bench import config as cfg
    monkeypatch.setattr(cfg, "NEMOTRON_TP_CROP_MARGIN_PX", 0)
    monkeypatch.setattr(cfg, "NEMOTRON_TP_CROP_MARGIN_RATIO", 0.0)
    fullpage = (_blk("0.05", "0.03", "Т", "0.9", "0.1", "Title") + "\n\n"
                + _blk("0.5", "0.5", "микро", "0.501", "0.501", "Table"))
    detection = ""
    counter = {"n": 0}

    def gen(png, mime, prompt, *, temperature, repetition_penalty, max_tokens):
        counter["n"] += 1
        res = fullpage if counter["n"] == 1 else detection
        return {"status": "ok", "answer": res, "latency_ms": 1.0,
                "tokens_in": 1, "tokens_out": 1, "http": 200}

    out = tp.parse_page_triple(_png_bytes(100, 100), generate=gen)
    # регион детектирован (union из fullpage), но кроп <8px -> 0 кропов,
    # raw без изменений
    assert out["triple"]["n_regions"] >= 1
    assert out["triple"]["n_crops"] == 0
    assert out["answer"] == fullpage


# --- интеграция с runner ---

_DB = (Path(__file__).parent.parent.parent / "ground_truth"
       / "vision_questions.db.json")
_PDF = (Path(__file__).parent.parent.parent / "ground_truth"
        / "vision_docs" / "V3-S1.pdf")


def _db_v3s1():
    if not _PDF.exists():
        return None
    return {"V3-S1": json.loads(_DB.read_text(encoding="utf-8"))["V3-S1"]}


def test_runner_process_one_nemotron_triple(tmp_path, monkeypatch):
    """Runner: рука nemotron_triple пишет модель nemotron_triple и метрики."""
    from vision_bench import runner
    db = _db_v3s1()
    if db is None:
        pytest.skip("нет V3-S1.pdf")

    fullpage = (_blk("0.05", "0.03", "**Тест**", "0.9", "0.1", "Title") + "\n\n"
                + _blk("0.1", "0.2", "| a |  |", "0.9", "0.5", "Table"))
    detection = "<x_0.1><y_0.2><x_0.9><y_0.5><class_Table>"
    crop_out = _blk("0.05", "0.1", "| a | 1 234 567 |", "0.95", "0.9", "Table")

    def gen(png, mime, prompt, *, temperature, repetition_penalty, max_tokens):
        if prompt == tp.DETECT_PROMPT:
            res = detection
        elif mime == "image/jpeg":
            res = crop_out
        else:
            res = fullpage
        return {"status": "ok", "answer": res, "latency_ms": 10.0,
                "tokens_in": 10, "tokens_out": 10, "http": 200}

    monkeypatch.setattr(runner.triple_pass, "_default_generate", gen)
    rec = runner._process_one("V3-S1", 1, _png_bytes(),
                              db["V3-S1"]["questions"], 100, "none",
                              "nemotron_triple")
    assert rec["model"] == "nemotron_triple"
    assert rec["status"] == "ok"
    assert rec["triple"]["n_crops"] == 1
    assert "1 234 567" in rec["answer"]
    assert rec["truncated"] is False


def test_run_meta_records_triple_settings(tmp_path, monkeypatch):
    """Полный прогон трёх рук: models в meta, nemotron_triple в results."""
    from vision_bench import runner
    db = _db_v3s1()
    if db is None:
        pytest.skip("нет V3-S1.pdf")
    monkeypatch.setattr(runner.client_vision, "ask_nemotron", lambda png: {
        "status": "ok", "answer": "x", "latency_ms": 1.0, "tokens_in": 1,
        "tokens_out": 1, "http": 200})
    monkeypatch.setattr(runner.client_vision, "ask_qwen", lambda png: {
        "status": "ok", "answer": "x", "latency_ms": 1.0, "tokens_in": 1,
        "tokens_out": 1, "http": 200})
    monkeypatch.setattr(runner.triple_pass, "parse_page_triple", lambda png: {
        "status": "ok", "answer": "x", "latency_ms": 3.0, "tokens_in": 3,
        "tokens_out": 3, "http": 200,
        "triple": {"n_regions": 0, "n_crops": 0,
                   "stage_latency_ms": {}, "crop_errors": 0}})
    run_dir = runner.run(["V3-S1"], db, workers=1, out_dir=tmp_path,
                         max_pages=1, dpis=[100], augment_mode="none")
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["models"] == ["nemotron", "nemotron_triple", "qwen"]
    assert "nemotron_tp_detect" in meta and "nemotron_tp_crop" in meta
    rows = [json.loads(l) for l in
            (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    assert {r["model"] for r in rows} == {"nemotron", "nemotron_triple",
                                          "qwen"}
    triple_rows = [r for r in rows if r["model"] == "nemotron_triple"]
    assert len(triple_rows) == 1
    assert triple_rows[0]["triple"]["n_crops"] == 0


