"""Тесты матрицы DPI: resolve_dpis (CLI) + рендер с явным dpi."""
from pathlib import Path

from vision_bench import config, render
from vision_bench.runner import resolve_dpis

import pytest


def test_resolve_dpis_default_from_env():
    """Без --dpis -> [VISION_DPI] из .env (обратная совместимость)."""
    assert resolve_dpis(None) == [config.PDF_DPI]
    assert resolve_dpis([]) == [config.PDF_DPI]


def test_resolve_dpis_matrix_dedup_order():
    assert resolve_dpis([150, 200]) == [150, 200]
    assert resolve_dpis([200, 150, 200]) == [200, 150]
    assert resolve_dpis([150]) == [150]


def test_resolve_dpis_coerces_int():
    assert resolve_dpis(["150", "200"]) == [150, 200]


def test_resolve_dpis_rejects_nonpositive():
    with pytest.raises(ValueError):
        resolve_dpis([0])
    with pytest.raises(ValueError):
        resolve_dpis([-100])


_PDF = (Path(__file__).parent.parent.parent / "ground_truth" / "vision_docs"
        / "V3-S1.pdf")


def test_render_explicit_dpi_changes_output():
    """render_pdf_streaming(dpi=...) переопределяет VISION_DPI из .env."""
    if not _PDF.exists():
        return  # skip if not generated
    pdf_bytes = _PDF.read_bytes()
    p150 = list(render.render_pdf_streaming(pdf_bytes, dpi=150))
    p200 = list(render.render_pdf_streaming(pdf_bytes, dpi=200))
    assert len(p150) == 1 and len(p200) == 1
    assert p150[0][0] == 1 and p200[0][0] == 1
    # 200 DPI -> больше пикселей -> больше PNG
    assert len(p200[0][1]) > len(p150[0][1])


def test_render_worker_args_backward_compat():
    """Воркер принимает и старый 3-тюпл, и новый 4-тюпл с dpi."""
    if not _PDF.exists():
        return
    pdf_bytes = _PDF.read_bytes()
    old = render._render_chunk_worker((pdf_bytes, 1, 1))
    new = render._render_chunk_worker((pdf_bytes, 1, 1, 200))
    assert len(old) == 1 and len(new) == 1
    assert len(new[0][1]) > len(old[0][1])
