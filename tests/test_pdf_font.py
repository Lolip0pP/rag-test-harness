import tempfile
import unittest
from pathlib import Path


class TestPdfCyrillicRoundTrip(unittest.TestCase):
    """1.3: PDF с кириллицей (стили генератора) извлекается pypdf обратно."""

    def test_cyrillic_round_trip(self):
        import generation.pdf_generator as pg  # регистрация шрифтов при импорте
        self.assertIn(pg._FONT_REG, ("DejaVuSans", "Arial"),
                      f"кириллический шрифт не зарегистрирован: {pg._FONT_REG}")
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import Paragraph, SimpleDocTemplate

        marker = "Код доступа: КX-7391-Тест"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.pdf"
            st = pg._styles()
            doc = SimpleDocTemplate(str(path), pagesize=A4)
            doc.build([
                Paragraph("Сводка по поставкам оборудования", st["title"]),
                Paragraph(marker, st["body"]),
                Paragraph("Ёжик, юла, фельдшерица — проверка кириллицы.",
                          st["body"]),
            ])
            from pypdf import PdfReader
            text = "\n".join(p.extract_text() or ""
                             for p in PdfReader(str(path)).pages)
        self.assertIn(marker, text)
        self.assertIn("фельдшерица", text)


if __name__ == "__main__":
    unittest.main()
