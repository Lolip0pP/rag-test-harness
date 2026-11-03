"""Генерация PDF через reportlab: generate_pdf_spec(spec) -> (path, facts).

В документ встраиваются seed-факты из спека:
  - факты (кроме descriptive) — в таблицу «Ключевые показатели» (стр. 2);
  - descriptive-факт — как «Резюме» на титульной странице;
  - схемы (type=scheme) — рисуются как Drawing (boxes + стрелки);
  - картинки (type=noise) — JPEG-шум через numpy/Pillow (даёт вес файлу);
  - формулы — отдельным блоком;
  - случайные таблицы и filler-текст добивают страницы и объём.
"""
import io
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from . import filler
from .common import COMPANY

# --- Кириллический шрифт: 1) DejaVuSans из репозитория (generation/fonts),
#     2) Arial из Windows, 3) fallback Helvetica (без кириллицы!) ---
_FONT_REG, _FONT_BOLD = "Helvetica", "Helvetica-Bold"
_REPO_FONTS = Path(__file__).resolve().parent / "fonts"
for _name, _path, _bold in (
    ("DejaVuSans", str(_REPO_FONTS / "DejaVuSans.ttf"), False),
    ("DejaVuSans-Bold", str(_REPO_FONTS / "DejaVuSans-Bold.ttf"), True),
    ("Arial", r"C:\Windows\Fonts\arial.ttf", False),
    ("ArialB", r"C:\Windows\Fonts\arialbd.ttf", True),
):
    try:
        pdfmetrics.registerFont(TTFont(_name, _path))
        if not _bold:
            _FONT_REG = _name
        else:
            _FONT_BOLD = _name
    except Exception:
        pass


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontName=_FONT_BOLD,
                                fontSize=20, leading=26),
        "h1": ParagraphStyle("h1", fontName=_FONT_BOLD, fontSize=14, leading=18,
                             spaceBefore=12, spaceAfter=6),
        "body": ParagraphStyle("body", fontName=_FONT_REG, fontSize=10, leading=14),
        "caption": ParagraphStyle("cap", fontName=_FONT_REG, fontSize=9, leading=12,
                                  alignment=1),
    }


def _noise_image(rng, w, h):
    """Случайный JPEG-шум (плохо сжимается — даёт вес файлу)."""
    nrng = np.random.default_rng(rng.randint(0, 2**32 - 1))
    arr = nrng.integers(30, 235, size=(h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    PILImage.fromarray(arr).save(buf, format="JPEG", quality=82)
    buf.seek(0)
    disp_w = 150 * mm
    disp_h = min(h / w * 150 * mm, 200 * mm)
    return Image(buf, width=disp_w, height=disp_h)


def _scheme_drawing(nodes, width=150 * mm):
    """Вертикальная схема: прямоугольники-узлы, соединённые стрелками."""
    box_h, gap = 14 * mm, 9 * mm
    height = len(nodes) * box_h + (len(nodes) - 1) * gap
    d = Drawing(width, height)
    box_w = 90 * mm
    x = (width - box_w) / 2
    for i, node in enumerate(nodes):
        y = height - (i + 1) * box_h - i * gap
        d.add(Rect(x, y, box_w, box_h, strokeColor=colors.black,
                   fillColor=colors.Color(0.9, 0.95, 1.0), strokeWidth=1))
        d.add(String(x + box_w / 2, y + box_h / 2 - 3, str(node),
                     fontName=_FONT_REG, fontSize=10, textAnchor="middle"))
        if i < len(nodes) - 1:
            ay = y - gap
            d.add(Line(x + box_w / 2, ay + gap, x + box_w / 2, ay + 2,
                       strokeColor=colors.black, strokeWidth=1.2))
            d.add(Polygon([x + box_w / 2 - 3, ay + 3, x + box_w / 2 + 3, ay + 3,
                           x + box_w / 2, ay], fillColor=colors.black,
                          strokeColor=colors.black))
    return d


def _fact_table(facts):
    rows = [["Ключевой показатель", "Значение", "Место"]]
    for f in facts:
        rows.append([f["label"], f["value"], f.get("loc") or "—"])
    t = Table(rows, colWidths=[75 * mm, 70 * mm, 25 * mm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), _FONT_REG),
        ("FONTNAME", (0, 0), (-1, 0), _FONT_BOLD),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.88, 0.92, 1.0)),
    ]))
    return t


def _spec_table(spec_tbl, rng):
    if spec_tbl.get("kind") == "random":
        data = filler.table_rows(rng, spec_tbl["rows"], spec_tbl["cols"],
                                 spec_tbl["header"])
    else:
        data = [spec_tbl["header"]] + spec_tbl["rows"]
    t = Table(data, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), _FONT_REG),
        ("FONTNAME", (0, 0), (-1, 0), _FONT_BOLD),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.88, 0.92, 1.0)),
    ]))
    return t

def generate_pdf_spec(spec: dict, out_dir: Path) -> tuple:
    """Создаёт PDF по спеку. Возвращает (path, facts)."""
    rng = filler.make_rng(spec["seed"])
    path = Path(out_dir) / f"{spec['id']}.pdf"
    styles = _styles()
    doc = SimpleDocTemplate(str(path), pagesize=A4, title=spec["title"],
                            author="RAG Test Harness",
                            leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm)
    story = []

    # --- Титульный лист ---
    story.append(Paragraph(spec["title"], styles["title"]))
    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph(spec.get("subtitle", ""), styles["body"]))
    story.append(Paragraph(f"{COMPANY} · RAG-тестовый документ", styles["body"]))
    story.append(Spacer(1, 10 * mm))
    desc = next((f for f in spec["facts"] if f["q_type"] == "descriptive"), None)
    if desc:
        story.append(Paragraph("Резюме", styles["h1"]))
        story.append(Paragraph(desc["value"], styles["body"]))

    # --- Стр. 2: ключевые показатели (все факты) ---
    story.append(PageBreak())
    story.append(Paragraph("Ключевые показатели", styles["h1"]))
    story.append(_fact_table(spec["facts"]))

    # --- Дополнительные материалы: таблицы / картинки / формулы ---
    extras = []
    for tbl in spec.get("tables", []):
        extras.append([Paragraph(tbl["title"], styles["caption"]),
                       _spec_table(tbl, rng), Spacer(1, 4 * mm)])
    for img in spec.get("images", []):
        if img["type"] == "scheme":
            flow = _scheme_drawing(img["nodes"])
        else:
            flow = _noise_image(rng, img["w"], img["h"])
        extras.append([Paragraph(img["title"], styles["caption"]), flow,
                       Spacer(1, 4 * mm)])
    for fm in spec.get("formulas", []):
        extras.append([Paragraph(fm, styles["body"])])

    # --- Разделы с filler'ом; extras распределены по разделам ---
    n_sections = spec["n_sections"]
    buckets = [[] for _ in range(n_sections)]
    for i, ex in enumerate(extras):
        buckets[i % n_sections].append(ex)
    for i in range(n_sections):
        story.append(PageBreak())
        story.append(Paragraph(f"Раздел {i + 1}. Операционные материалы",
                               styles["h1"]))
        for _ in range(spec["paras_per_section"]):
            story.append(Paragraph(filler.paragraph(rng), styles["body"]))
            story.append(Spacer(1, 3 * mm))
        for ex in buckets[i]:
            story.extend(ex)

    doc.build(story)
    return path, spec["facts"]
