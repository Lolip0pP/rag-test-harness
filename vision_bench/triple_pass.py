"""Triple-pass парсинг Nemotron (M10): fullpage + detection + Table/Chart crops.

Порт референс-логики NVIDIA из репозитория nvidia/Nemotron-3.5-Parse
(nemotron_parse/inference.py: DocumentParser.parse(mode="triple"),
nemotron_parse/engine/{merge,regions,geometry}.py). Мы обращаемся к модели
через OpenAI-совместимый endpoint LiteLLM (не в нашем процессе vLLM),
поэтому оркестрацию проходов делаем сами:

  1. fullpage: TASK_PROMPT -> markdown всей страницы (как single pass).
  2. detection: DETECT_PROMPT (output_no_text) -> независимые bbox-регионы.
  3. crops: для каждого региона Table/Chart из ОБЪЕДИНЕНИЯ (union) детекции
     и полнопажного парса — кроп картинки (margin 12px + 4%), JPEG q95,
     повторный парс кропа тем же TASK_PROMPT.
  4. merge (guarded): crop-блок замещает пересекающийся (IoU>=0.5) блок того
     же класса в полнопажном результате; непересекающиеся добавляются по
     reading order.

Референсные настройки генерации NVIDIA (reference/dflash2-passes):
fullpage/detection temp 0.2 rep 1.05 cap 8744/4096; crops temp 0.1 rep 1.0
cap 8744. Мы по умолчанию держим temperature=0 (greedy), как в нашей
single-pass руке, чтобы изолировать эффект СТРАТЕГИИ проходов от эффекта
сэмплинга; референсные значения включаются через .env (NEMOTRON_TP_*).
Merge policy: "guarded" — одна гипотеза на регион (детерминизм оценки;
DocumentParser(merge_policy="guarded") в терминах NVIDIA).

Модуль офлайн-тестируем: генерация инжектится через callable `generate`.
"""
from __future__ import annotations

import dataclasses
import io
import re
from typing import Callable, List, Optional

from vision_bench import config
from vision_bench.prompts import TASK_PROMPT as PROMPT

# Detection-промпт: точная копия DETECT_PROMPT из nemotron_parse/inference.py
DETECT_PROMPT = (
    "</s><s><predict_bbox><predict_classes><output_no_text><predict_no_text_in_pic>"
)

CANVAS_W, CANVAS_H = 1664.0, 2048.0  # референс: canvas 1664x2048, pad top-left

# Блок модели: <x_л><y_в>тело<x_п><y_н><class_Имя> (копия merge.BLOCK_RE)
BLOCK_RE = re.compile(
    r"<x_(\d+(?:\.\d+)?)><y_(\d+(?:\.\d+)?)>(.*?)"
    r"<x_(\d+(?:\.\d+)?)><y_(\d+(?:\.\d+)?)><class_([^>]+)>",
    re.DOTALL,
)

REGION_CLASSES = {"table", "chart"}


@dataclasses.dataclass
class Block:
    """Блок предсказания: нормализованный bbox + тело + класс."""
    x1: float
    y1: float
    body: str
    x2: float
    y2: float
    cls: str
    raw: str

    @property
    def bbox(self):
        left, right = sorted((self.x1, self.x2))
        top, bottom = sorted((self.y1, self.y2))
        return (left, top, right, bottom)

    @property
    def label(self):
        return self.cls.lower()


# --- Разбор вывода модели ---------------------------------------------------

def parse_blocks(raw: str) -> List[Block]:
    """Все блоки `<x_..><y_..>body<x_..><y_..><class_X>` из сырого вывода."""
    out = []
    for m in BLOCK_RE.finditer(raw or ""):
        x1, y1, body, x2, y2, cls = m.groups()
        out.append(Block(float(x1), float(y1), body, float(x2), float(y2),
                         cls, m.group(0)))
    return out


def region_blocks(raw: str) -> List[Block]:
    """Только Table/Chart блоки (регионы для кропов)."""
    return [b for b in parse_blocks(raw) if b.label in REGION_CLASSES]


# --- Геометрия (порт engine/geometry.py) ------------------------------------

def _clamp(v: float) -> float:
    return max(0.0, min(1.0, v))


def model_bbox_to_image_norm(bbox, width: int, height: int) -> tuple:
    """Координаты модели -> нормализованные к изображению.

    Model card NVIDIA: «Scale x coordinates by the evaluated image width
    and y coordinates by its height». Наш endpoint (NaViT dynamic
    rectangular preprocessing) нормализует к изображению, поэтому:
    >1.5 и <=1000 — 1000-фрейм (делим на 1000); >1000 — пиксельные
    (делим на w/h); иначе уже нормализованы. (Canvas-трансформ 1664x2048
    из reference-пайплайна NVIDIA не применяется: он нужен только при
    фиксированном паддинге страницы на canvas.)
    """
    x1, y1, x2, y2 = bbox
    max_coord = max(abs(x1), abs(y1), abs(x2), abs(y2))
    if 1.5 < max_coord <= 1000.0:
        norm = (x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0)
    elif max_coord > 1000.0:
        norm = (x1 / max(1, width), y1 / max(1, height),
                x2 / max(1, width), y2 / max(1, height))
    else:
        norm = (x1, y1, x2, y2)
    left, right = sorted((_clamp(norm[0]), _clamp(norm[2])))
    top, bottom = sorted((_clamp(norm[1]), _clamp(norm[3])))
    return (left, top, right, bottom)


def crop_bbox_pixels(bbox_norm, width: int, height: int, *,
                     margin_px: int = 12,
                     margin_ratio: float = 0.04) -> tuple:
    """Нормализованный bbox -> пиксельный кроп с полями (порт crop_bbox_pixels)."""
    x1, y1, x2, y2 = bbox_norm
    px1, py1, px2, py2 = x1 * width, y1 * height, x2 * width, y2 * height
    mx = margin_px + (px2 - px1) * margin_ratio
    my = margin_px + (py2 - py1) * margin_ratio
    left = max(0, int(px1 - mx))
    top = max(0, int(py1 - my))
    right = min(width, int(px2 + mx) + 1)
    bottom = min(height, int(py2 + my) + 1)
    return (left, top, right, bottom)


# --- Union регионов (порт engine/regions.py) --------------------------------

def iou(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def select_union_regions(detected: List[Block], direct: List[Block],
                         max_regions: int = 80) -> List[Block]:
    """Union детекции и полнопажных регионов (порт select_union_regions):
    к детекции добавляем полнопажные регионы, если нет такого же класса с
    IoU>=0.85; затем отбрасываем добавки, пересекающиеся с оригиналом
    детекции с IoU>=0.5 (уже покрыты)."""
    boxes = list(detected)
    for box in direct:
        if any(box.label == b.label and iou(box.bbox, b.bbox) >= 0.85
               for b in boxes):
            continue
        boxes.append(box)
    boxes = boxes[:max_regions]
    boxes = [b for i, b in enumerate(boxes)
             if i < len(detected)
             or not any(b.label == o.label and iou(b.bbox, o.bbox) >= 0.5
                        for o in detected)]
    return boxes


# --- Merge (guarded, упрощённый порт merge_crops/replace_guarded) -----------

def _fmt(v: float) -> str:
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return s if s else "0"


def make_block_raw(bbox, cls: str, body: str) -> str:
    """Собирает блок в формате модели (в координатах страницы)."""
    x1, y1, x2, y2 = bbox
    return (f"<x_{_fmt(x1)}><y_{_fmt(y1)}>{body}"
            f"<x_{_fmt(x2)}><y_{_fmt(y2)}><class_{cls}>")


def merge_crops_guarded(raw: str, candidates: List[Block]) -> str:
    """Guarded merge: crop-блок замещает пересекающийся (IoU>=0.5) оригинал
    того же класса; непересекающиеся кандидаты добавляются по reading order.
    Упрощение относительно reference «alternatives»: остаётся одна гипотеза
    на регион (детерминизм для оценки; == merge_policy="guarded" у NVIDIA)."""
    originals = parse_blocks(raw)
    if not originals or not candidates:
        return raw
    used = set()
    replacements = {}  # index -> Block
    additions: List[Block] = []
    for c in sorted(candidates, key=lambda b: (b.bbox[1], b.bbox[0])):
        best_i, best_v = None, 0.5
        for i, o in enumerate(originals):
            if i in used or o.label != c.label:
                continue
            v = iou(o.bbox, c.bbox)
            if v >= best_v:
                best_i, best_v = i, v
        repl = Block(c.x1, c.y1, c.body, c.x2, c.y2, c.cls,
                     make_block_raw(c.bbox, c.cls, c.body))
        if best_i is not None:
            used.add(best_i)
            replacements[best_i] = repl
        elif not any(iou(o.bbox, c.bbox) >= 0.5 for o in originals):
            additions.append(repl)
    if not replacements and not additions:
        return raw
    merged = [replacements.get(i, o) for i, o in enumerate(originals)]
    for add in additions:
        key = (add.bbox[1], add.bbox[0])
        pos = len(merged)
        for i, blk in enumerate(merged):
            if (blk.bbox[1], blk.bbox[0]) > key:
                pos = i
                break
        merged.insert(pos, add)
    return "\n\n".join(b.raw for b in merged).strip()


# --- Оркестрация triple pass ------------------------------------------------

GenerateFn = Callable[..., dict]


def _default_generate(png_bytes: bytes, mime: str, prompt: str, *,
                      temperature: float, repetition_penalty: float,
                      max_tokens: int) -> dict:
    """Стандартная генерация через Nemotron endpoint (LiteLLM)."""
    from vision_bench import client_vision
    return client_vision.ask_nemotron_stage(
        png_bytes, mime=mime, prompt=prompt, temperature=temperature,
        repetition_penalty=repetition_penalty, max_tokens=max_tokens)


def parse_page_triple(png_bytes: bytes, generate: Optional[GenerateFn] = None,
                      *, max_regions: int = None) -> dict:
    """Triple pass одной страницы. Возвращает:
        status: "ok" | "error" (по fullpage-проходу)
        answer: объединённый сырой markdown (с координатными токенами; их
                чистит parse_nemotron_output в runner'е)
        latency_ms: суммарное время всех запросов
        tokens_in/tokens_out: суммарные
        http: статус fullpage-запроса
        triple: {"n_regions", "n_crops", "stage_latency_ms", "crop_errors"}
    """
    generate = generate or _default_generate
    max_regions = max_regions or config.NEMOTRON_TP_MAX_REGIONS
    from PIL import Image
    image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    width, height = image.size

    lat_total = 0.0
    tin_total = 0
    tout_total = 0
    stage_lat = {"fullpage": 0.0, "detection": 0.0, "crop": 0.0}
    crop_errors = 0
    last_crop_error = None

    def run_stage(png: bytes, mime: str, prompt: str, stage: str) -> dict:
        nonlocal lat_total, tin_total, tout_total
        s = (config.NEMOTRON_TP_DETECT_SETTINGS if stage == "detection"
             else config.NEMOTRON_TP_CROP_SETTINGS if stage == "crop"
             else config.NEMOTRON_TP_FULLPAGE_SETTINGS)
        res = generate(png, mime, prompt, temperature=s["temperature"],
                       repetition_penalty=s["repetition_penalty"],
                       max_tokens=s["max_tokens"])
        lat = float(res.get("latency_ms") or 0.0)
        lat_total += lat
        stage_lat[stage] += lat
        tin_total += int(res.get("tokens_in") or 0)
        tout_total += int(res.get("tokens_out") or 0)
        return res

    # 1. fullpage (как single pass)
    full = run_stage(png_bytes, "image/png", PROMPT, "fullpage")
    raw_full = full.get("answer", "") or ""
    if full.get("status") != "ok":
        return {"status": "error", "answer": raw_full,
                "latency_ms": round(lat_total, 1), "tokens_in": tin_total,
                "tokens_out": tout_total, "http": full.get("http"),
                "triple": {"n_regions": 0, "n_crops": 0,
                           "stage_latency_ms": stage_lat, "crop_errors": 0}}

    # 2. регионы: полнопажные + независимая детекция -> union
    direct = []
    for b in region_blocks(raw_full):
        bn = model_bbox_to_image_norm(b.bbox, width, height)
        direct.append(Block(bn[0], bn[1], b.body, bn[2], bn[3], b.cls, b.raw))
    regions: List[Block] = []
    if config.NEMOTRON_TRIPLE_ENABLED:
        det = run_stage(png_bytes, "image/png", DETECT_PROMPT, "detection")
        detected = []
        for b in region_blocks(det.get("answer", "") or ""):
            bn = model_bbox_to_image_norm(b.bbox, width, height)
            if bn[2] <= bn[0] or bn[3] <= bn[1]:
                continue
            detected.append(Block(bn[0], bn[1], b.body, bn[2], bn[3],
                                  b.cls, b.raw))
        regions = select_union_regions(detected, direct, max_regions)
    else:
        regions = direct  # фактически double pass (для диагностики)

    # 3. кропы (JPEG q95, как в референсе) и повторный парс
    crop_blocks: List[Block] = []
    for reg in regions:
        pixels = crop_bbox_pixels(
            reg.bbox, width, height,
            margin_px=config.NEMOTRON_TP_CROP_MARGIN_PX,
            margin_ratio=config.NEMOTRON_TP_CROP_MARGIN_RATIO)
        if pixels[2] - pixels[0] < 8 or pixels[3] - pixels[1] < 8:
            continue
        crop_img = image.crop(pixels)
        stream = io.BytesIO()
        crop_img.save(stream, format="JPEG", quality=95)
        crop_bytes = stream.getvalue()
        try:
            res = run_stage(crop_bytes, "image/jpeg", PROMPT, "crop")
        except Exception as exc:  # noqa: BLE85 — ошибка кропа не роняет страницу
            crop_errors += 1
            last_crop_error = f"{type(exc).__name__}: {exc}"
            continue
        if res.get("status") != "ok":
            crop_errors += 1
            continue
        cw, ch = crop_img.size
        cx1, cy1, cx2, cy2 = pixels
        for b in region_blocks(res.get("answer", "") or ""):
            # координаты кропа (crop-local) -> страница, через пиксели кропа
            nx1, ny1, nx2, ny2 = b.bbox
            page_bbox = ((cx1 + nx1 * cw) / width, (cy1 + ny1 * ch) / height,
                         (cx1 + nx2 * cw) / width, (cy1 + ny2 * ch) / height)
            page_bbox = (_clamp(page_bbox[0]), _clamp(page_bbox[1]),
                         _clamp(page_bbox[2]), _clamp(page_bbox[3]))
            if page_bbox[2] <= page_bbox[0] or page_bbox[3] <= page_bbox[1]:
                continue
            crop_blocks.append(Block(page_bbox[0], page_bbox[1], b.body,
                                     page_bbox[2], page_bbox[3], b.cls, b.raw))

    # 4. guarded merge
    merged = merge_crops_guarded(raw_full, crop_blocks) if crop_blocks else raw_full

    return {
        "status": "ok",
        "answer": merged,
        "latency_ms": round(lat_total, 1),
        "tokens_in": tin_total,
        "tokens_out": tout_total,
        "http": full.get("http"),
        "triple": {
            "n_regions": len(regions),
            "n_crops": len(crop_blocks),
            "stage_latency_ms": {k: round(v, 1) for k, v in stage_lat.items()},
            "crop_errors": crop_errors,
                           "last_crop_error": last_crop_error,
        },
    }
