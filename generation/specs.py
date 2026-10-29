"""Спеки 12 тестовых документов (PDF-S1..S6, XLSX-S1..S6) со seed-фактами.

Fact:
  label / value      — как факт встраивается в документ
  question / expected— вопрос и эталонный ответ (ground truth)
  expected_type      — numeric | text | none (descriptive)
  q_type             — numeric | factual | comparative | descriptive | multimodal
Для XLSX у факта может быть "compute" — значение вычисляется генератором из
сгенерированных данных, поэтому ground truth всегда соответствует файлу.
"""
from .common import COMPANY, F  # noqa: F401
from .spec_pdf import PDF_SPECS
from .spec_xlsx import XLSX_SPECS

ALL_SPECS = PDF_SPECS + XLSX_SPECS

