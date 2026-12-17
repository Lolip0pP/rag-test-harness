"""Тесты цветовой индикации таблиц отчёта."""
from pathlib import Path

from vision_bench.report import (_cls_acc, _cls_delta, _cls_fb, _cls_rel,
                                 _td, build_report)


def test_cls_acc_thresholds():
    assert _cls_acc(0.95) == "g"
    assert _cls_acc(0.9) == "g"
    assert _cls_acc(0.85) == "y"
    assert _cls_acc(0.7) == "y"
    assert _cls_acc(0.69) == "r"
    assert _cls_acc(None) == ""


def test_cls_fb_thresholds():
    assert _cls_fb(0) == "g"
    assert _cls_fb(0.1) == "y"
    assert _cls_fb(0.2) == "y"
    assert _cls_fb(0.21) == "r"
    assert _cls_fb(None) == ""


def test_cls_relative():
    assert _cls_rel([10, 20], 10) == "g"          # минимум — лучший
    assert _cls_rel([10, 20], 20) == "r"
    assert _cls_rel([10, 20], 10, lower_better=False) == "r"
    assert _cls_rel([10, 20], 20, lower_better=False) == "g"
    assert _cls_rel([10], 10) == ""               # одна модель — не красим
    assert _cls_rel([], None) == ""


def test_cls_delta_and_td():
    assert _cls_delta(0.1) == "g"
    assert _cls_delta(-0.1) == "r"
    assert _cls_delta(0) == "n"
    assert _cls_delta(None) == ""
    assert _td("g", 0.95, "{:.3f}") == "<td class='g'>0.950</td>"
    assert _td("", 5, "{}") == "<td>5</td>"


def test_real_report_has_colors_and_legend():
    run_dir = (Path(__file__).parent.parent.parent / "results"
               / "run_20261217_135417")
    if not (run_dir / "evaluation.json").exists():
        return
    out = build_report(run_dir)
    html = out.read_text(encoding="utf-8")
    assert "legend" in html
    assert "td.g" in html
    assert "class='g'" in html or "class='r'" in html
    # md_valid 0.842 у qwen должен быть жёлтым, 1.0 у nemotron — зелёным
    assert html.count("class='y'") >= 1
