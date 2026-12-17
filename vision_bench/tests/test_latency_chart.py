"""Тесты графика распределения latency (inline SVG) в отчёте."""
import json
from pathlib import Path

from vision_bench.report import (_latency_svg, _load_page_latencies, _pct,
                                 NEM_COLOR, QWEN_COLOR)


def _lat(lats_nem, lats_qwen):
    return {"nemotron": list(lats_nem), "qwen": list(lats_qwen)}


def test_pct_interpolation():
    assert _pct([], 50) == 0.0
    assert _pct([100], 95) == 100.0
    assert _pct([100, 200], 50) == 150.0


def test_svg_contains_both_series_and_colors():
    svg = _latency_svg(_lat([1000, 1200, 900], [18000, 21000, 25000]))
    assert NEM_COLOR in svg and QWEN_COLOR in svg
    assert "Nemotron" in svg and "Qwen3.8" in svg
    assert "p50" in svg and "p95" in svg
    assert svg.startswith("<svg") and svg.endswith("</svg>")


def test_svg_deterministic():
    lat = _lat([1000, 5000, 2000], [15000, 22000, 9000])
    assert _latency_svg(lat) == _latency_svg(lat)


def test_svg_outliers_clamped_to_p99():
    """Один огромный timeout не должен растянуть ось X."""
    lat = _lat([1000.0] * 20, [20000.0] * 20)
    svg = _latency_svg(lat)
    # ось X ~ p99 (около 20000), а не максимум-выброс; подписи оси есть
    assert "ms</text>" in svg
    # максимум подписи оси X < выброса в 10 раз
    import re
    labels = [float(m) for m in re.findall(r">([0-9.]+) ms<", svg)]
    assert max(labels) < 10 * 20000


def test_svg_empty_when_no_data():
    assert _latency_svg({}) == ""
    assert _latency_svg({"nemotron": [], "qwen": []}) == ""


def test_load_page_latencies_dedup_and_model_split(tmp_path):
    rows = [
        {"model": "nemotron", "file_id": "F", "page": 1, "dpi": 200,
         "aug": "none", "latency_ms": 100.0},
        {"model": "nemotron", "file_id": "F", "page": 1, "dpi": 200,
         "aug": "none", "latency_ms": 100.0},  # дубль-строка (2 факта)
        {"model": "qwen", "file_id": "F", "page": 1, "dpi": 200,
         "aug": "none", "latency_ms": 5000.0},
        {"model": "nemotron", "file_id": "F", "page": 1, "dpi": 200,
         "aug": "scan_l1", "latency_ms": 150.0},  # другой aug — отдельно
    ]
    p = tmp_path / "results.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    lat = _load_page_latencies(tmp_path)
    assert lat["nemotron"] == [100.0, 150.0]
    assert lat["qwen"] == [5000.0]


def test_load_page_latencies_missing_file(tmp_path):
    assert _load_page_latencies(tmp_path) == {}


def test_real_old_run_report_has_chart():
    run_dir = (Path(__file__).parent.parent.parent / "results"
               / "run_20261217_130404")
    if not (run_dir / "results.jsonl").exists():
        return
    lat = _load_page_latencies(run_dir)
    assert len(lat["nemotron"]) >= 1 and len(lat["qwen"]) >= 1
