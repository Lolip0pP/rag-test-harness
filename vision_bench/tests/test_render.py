"""Тесты render (single-process, без ProcessPool)."""
from pathlib import Path
from vision_bench import render


def test_render_single_page():
    """Рендер 1-страничного PDF (V3-S1)."""
    pdf_path = Path(__file__).parent.parent.parent / "ground_truth" / "vision_docs" / "V3-S1.pdf"
    if not pdf_path.exists():
        return  # skip if not generated
    pdf_bytes = pdf_path.read_bytes()
    pages = list(render.render_pdf_streaming(pdf_bytes))
    assert len(pages) == 1
    idx, png = pages[0]
    assert idx == 1
    assert len(png) > 1000  # PNG > 1KB
