"""Парсинг ответа Nemotron (<predict_*> теги) в markdown.

Nemotron (Nestle/Nemotron-3.5-Parse) возвращает ответ в формате:
    <s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>
    ... markdown-контент ...
    <end>

Этот модуль извлекает markdown-контент и нормализует его.
Если теги не найдены — возвращает исходный текст (fallback: модель
возможно уже вернула markdown напрямую).
"""
from __future__ import annotations

import re


# Теги Nemotron-parse (в начале ответа)
_NEMOTRON_HEADER_RE = re.compile(
    r"^<s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>\s*",
    re.DOTALL,
)

# Конец ответа (опциональный)
_NEMOTRON_FOOTER_RE = re.compile(r"\s*<end>\s*$", re.DOTALL)

# Альтернативный формат: теги могут быть в любом порядке
_NEMOTRON_TAGS_RE = re.compile(
    r"<s><s>(?:<predict_bbox><predict_classes><output_markdown><predict_text_in_pic>)\s*",
    re.DOTALL,
)

# M1: построчные служебные токены Nemotron, которые ОСТАЮТСЯ в markdown-теле
# (в отличие от шапки <s><s><predict_*>): координаты bbox, semantic-class, и
# прочие control-теги. Они ломают substring-матч (ложные промахи) и завышают
# compression ratio, потому их счищаем ДО нормализации/оценки.
#   <x_0.2666>  <y_0.0945>  <class_Title>  <predict_bbox>  <noprint> ...
_COORD_TOKEN_RE = re.compile(
    r"<(?:x|y)_[\d.]+>|<class_[A-Za-z0-9_\-]+>|"
    r"<predict_(?:bbox|classes|text_in_pic)>|<noprint>|</?noprint>"
)


def strip_coord_tokens(text: str) -> str:
    """Убирает координатные/классовые токены из markdown-тела (M1).

    Оставляет нормальный текст, таблицы, \\begin{tabular} и т.п. Только
    служебные токены вида <x_..>/<y_..>/<class_..> и control-теги.
    """
    if not text:
        return text
    return _COORD_TOKEN_RE.sub("", text)


def parse_nemotron_output(raw: str) -> str:
    """Извлекает markdown из ответа Nemotron.

    Если теги не найдены — возвращает исходный текст (модель могла
    вернуть markdown напрямую, без тегов).
    """
    if not raw:
        return ""

    text = raw.strip()

    # 1. Попробовать стандартный формат: <s><s><predict_*> ... <end>
    m = _NEMOTRON_HEADER_RE.match(text)
    if m:
        text = text[m.end():]
        # Убрать <end> в конце (если есть)
        text = _NEMOTRON_FOOTER_RE.sub("", text)
        return strip_coord_tokens(text.strip())

    # 2. Альтернативный: теги в начале, но без <s><s>
    m2 = _NEMOTRON_TAGS_RE.match(text)
    if m2:
        text = text[m2.end():]
        text = _NEMOTRON_FOOTER_RE.sub("", text)
        return strip_coord_tokens(text.strip())

    # 3. Fallback: нет тегов — возвращаем как есть (markdown напрямую).
    # M1: чистим координатные токены во всех случаях (модель могла их вставить
    # и в «чистый» markdown).
    return strip_coord_tokens(text.strip())


def is_nemotron_format(raw: str) -> bool:
    """True, если ответ содержит <predict_*> теги (формат Nemotron)."""
    return bool(raw and "<predict_" in raw)
