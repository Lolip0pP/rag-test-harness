"""Аугментации страницы-рендера (PIL): оси деградации, блок A (CHECKLIST).

Симуляция того, «что пришлёт живой пользователь»: шумный скан, низкое
качество JPEG, перекос, обрезка краёв, фото с телефона (тень + перспектива).

Свойства всех аугментаций:
  * параметризованные — имя спека + уровень (см. AUGS и PRESETS);
  * детерминированные — seed выводится из (file_id, page, dpi, aug)
    через seed_rng(), повторный прогон даёт те же картинки;
  * PNG-in / PNG-out (apply_png), удобные для пайплайна runner'а.

Режимы --augment (A3):
  none — без аугментаций (только исходный рендер);
  scan — исходный + пресеты сканера scan_l1/l2/l3 (растущая деградация);
  all  — исходный + ВСЯ матрица одиночных аугментаций (шум, S&P, blur,
         JPEG 30/60/90, поворот ±1°/±3°, skew, обрезка, gray, контраст)
         + пресеты «фото с телефона» photo1/2/3.
"""
from __future__ import annotations

import hashlib
import io
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

WHITE = (255, 255, 255)


def seed_rng(*parts) -> random.Random:
    """Детерминированный rng из произвольных частей (file_id, page, ...)."""
    key = "|".join(str(p) for p in parts)
    h = hashlib.md5(key.encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def _np_rng(rng: random.Random) -> np.random.Generator:
    """numpy-генератор, засеянный из python-rng (для быстрых операций)."""
    return np.random.default_rng(rng.getrandbits(64))


# ------------------------------------------------------------------
# Примитивы: каждый принимает (img, rng, *параметры) -> PIL.Image (RGB)
# ------------------------------------------------------------------

def add_gauss_noise(img, rng, sigma):
    """A2a: гауссов шум (sigma — стандартное отклонение)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = _np_rng(rng).normal(0.0, sigma, arr.shape)
    out = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def add_salt_pepper(img, rng, amount):
    """A2a: salt & pepper (amount — доля пикселей, поровну salt/pepper)."""
    arr = np.asarray(img.convert("RGB")).copy()
    mask = _np_rng(rng).random(arr.shape[:2])
    arr[mask < amount / 2] = 255
    arr[(mask >= amount / 2) & (mask < amount)] = 0
    return Image.fromarray(arr)


def blur_gauss(img, rng, radius):
    """A2b: гауссово размытие."""
    return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius))


def blur_box(img, rng, radius):
    """A2b: box-размытие."""
    return img.convert("RGB").filter(ImageFilter.BoxBlur(radius))


def jpeg_recompress(img, rng, quality):
    """A2b: перекодирование в JPEG (quality 30/60/90) и обратно в PIL."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def rotate(img, rng, angle):
    """A2c: поворот на angle градусов (фон — белый)."""
    return img.convert("RGB").rotate(
        float(angle), expand=True, resample=Image.BICUBIC, fillcolor=WHITE)


def skew(img, rng, shear):
    """A2c: горизонтальный сдвиг (shear — тангенс угла, 0.02..0.08)."""
    w, h = img.size
    return img.convert("RGB").transform(
        (w, h), Image.AFFINE, (1, shear, -shear * h, 0, 1, 0),
        resample=Image.BICUBIC, fillcolor=WHITE)


def crop_edges(img, rng, frac):
    """A2c: обрезка краёв (frac — доля от ширины/высоты с каждой стороны)."""
    w, h = img.size
    dx, dy = max(1, int(w * frac)), max(1, int(h * frac))
    return img.convert("RGB").crop((dx, dy, w - dx, h - dy))


def to_grayscale(img, rng):
    """A2d: ч/б (скан без цвета)."""
    return img.convert("L").convert("RGB")


def low_contrast(img, rng, factor):
    """A2d: понижение контраста (factor < 1 — блёклое изображение)."""
    return ImageEnhance.Contrast(img.convert("RGB")).enhance(float(factor))


def add_shadow(img, rng, strength):
    """A2d: тень (тёмный градиент от случайного угла — палец/телефон)."""
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    h, w = arr.shape[:2]
    gx, gy = rng.choice([0, 1]), rng.choice([0, 1])
    xs = np.linspace(1 - strength, 1.0, w) if gx == 0 else \
        np.linspace(1.0, 1 - strength, w)
    ys = np.linspace(1 - strength, 1.0, h) if gy == 0 else \
        np.linspace(1.0, 1 - strength, h)
    shade = np.minimum.outer(ys, xs)[..., None]
    out = np.clip(arr * shade, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def perspective(img, rng, jitter):
    """A2d: «фото под углом» — случайный джиттер углов (доля от размера)."""
    img = img.convert("RGB")
    w, h = img.size

    def jit(x, y):
        return (x + rng.uniform(-jitter, jitter) * w,
                y + rng.uniform(-jitter, jitter) * h)

    # QUAD: углы ИСХОДНИКА (NW, SW, SE, NE) маппятся в прямоугольник выхода
    quad = jit(0, 0) + jit(0, h) + jit(w, h) + jit(w, 0)
    return img.transform((w, h), Image.QUAD, quad,
                         resample=Image.BICUBIC, fillcolor=WHITE)


# ------------------------------------------------------------------
# Реестр одиночных спеков (AUGS) — единицы матрицы деградации.
# ------------------------------------------------------------------

AUGS: dict = {}


def _reg(name):
    def deco(fn):
        AUGS[name] = fn
        return fn
    return deco


# A2a: шум
for _s in (6, 12, 25):
    @_reg(f"gauss{_s}")
    def _gauss(img, rng, _s=_s):
        return add_gauss_noise(img, rng, _s)

for _p in (0.05, 2.0, 5.0):  # проценты пикселей
    @_reg(f"sp{_p:g}")
    def _sp(img, rng, _p=_p):
        return add_salt_pepper(img, rng, _p / 100.0)

# A2b: размытие
@_reg("blur1")
def _blur1(img, rng):
    return blur_gauss(img, rng, 1.0)

@_reg("blur25")
def _blur25(img, rng):
    return blur_gauss(img, rng, 2.5)

@_reg("boxblur2")
def _boxblur2(img, rng):
    return blur_box(img, rng, 2.0)

# A2b: JPEG-сжатие
for _q in (30, 60, 90):
    @_reg(f"jpeg{_q}")
    def _jpeg(img, rng, _q=_q):
        return jpeg_recompress(img, rng, _q)

# A2c: поворот (в т.ч. отрицательные углы) и сдвиг
@_reg("rotate1")
def _rot1(img, rng):
    return rotate(img, rng, 1.0)

@_reg("rotate-1")
def _rotm1(img, rng):
    return rotate(img, rng, -1.0)

@_reg("rotate3")
def _rot3(img, rng):
    return rotate(img, rng, 3.0)

@_reg("rotate-3")
def _rotm3(img, rng):
    return rotate(img, rng, -3.0)

for _sh, _nm in ((0.02, "skew1"), (0.05, "skew2")):
    @_reg(_nm)
    def _skew(img, rng, _sh=_sh):
        return skew(img, rng, _sh)

# A2c: обрезка краёв
for _f, _nm in ((0.02, "crop2"), (0.05, "crop5")):
    @_reg(_nm)
    def _crop(img, rng, _f=_f):
        return crop_edges(img, rng, _f)

# A2d: grayscale и низкий контраст
@_reg("gray")
def _gray(img, rng):
    return to_grayscale(img, rng)

for _f, _nm in ((0.3, "contrast30"), (0.6, "contrast60")):
    @_reg(_nm)
    def _contr(img, rng, _f=_f):
        return low_contrast(img, rng, _f)


# ------------------------------------------------------------------
# Пресеты: «сканер» (scan_l1..l3) и «фото с телефона» (photo1..3).
# Пресет = последовательность примитивов [(fn_name, param), ...].
# ------------------------------------------------------------------

_PRIMITIVES = {
    "gauss_noise": add_gauss_noise,
    "saltpepper": add_salt_pepper,
    "blur_gauss": blur_gauss,
    "jpeg": jpeg_recompress,
    "rotate": rotate,
    "skew": skew,
    "gray": lambda img, rng: to_grayscale(img, rng),
    "shadow": add_shadow,
    "perspective": perspective,
    "contrast": low_contrast,
}

SCAN_PRESETS: dict = {
    "scan_l1": [("jpeg", 60), ("gauss_noise", 6)],
    "scan_l2": [("gray", None), ("jpeg", 40), ("gauss_noise", 10),
                ("rotate", 1.0)],
    "scan_l3": [("gray", None), ("jpeg", 30), ("saltpepper", 0.015),
                ("blur_gauss", 1.2), ("rotate", 2.5), ("skew", 0.02)],
}

PHOTO_PRESETS: dict = {
    "photo1": [("perspective", 0.02), ("shadow", 0.25),
               ("gauss_noise", 4), ("jpeg", 85)],
    "photo2": [("perspective", 0.04), ("shadow", 0.4),
               ("gauss_noise", 7), ("jpeg", 70)],
    "photo3": [("perspective", 0.06), ("shadow", 0.5),
               ("gauss_noise", 10), ("contrast", 0.7), ("jpeg", 55)],
}

PRESETS = {**SCAN_PRESETS, **PHOTO_PRESETS}


def apply_spec(img: Image.Image, spec: str, rng: random.Random = None):
    """Применяет спек к PIL-изображению.

    spec: "none" | имя из AUGS | имя пресета (scan_lN / photoN).
    rng: None -> random.Random(0) (всё равно детерминированно).
    """
    rng = rng or random.Random(0)
    if spec in (None, "", "none"):
        return img.convert("RGB")
    if spec in AUGS:
        return AUGS[spec](img, rng)
    if spec in PRESETS:
        for fn_name, param in PRESETS[spec]:
            fn = _PRIMITIVES[fn_name]
            img = fn(img, rng) if param is None else fn(img, rng, param)
        return img
    raise KeyError(f"unknown augmentation spec: {spec!r}")


def apply_png(png_bytes: bytes, spec: str, seed=None) -> bytes:
    """PNG-байты -> аугментированные PNG-байты (детерминированно по seed)."""
    img = Image.open(io.BytesIO(png_bytes))
    rng = seed_rng(*seed) if seed is not None else random.Random(0)
    out = apply_spec(img, spec, rng)
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def variants_for_mode(mode: str) -> list:
    """--augment -> список спеков прогона (всегда с базой "none" первым).

    none -> ["none"]
    scan -> ["none", scan_l1, scan_l2, scan_l3]
    all  -> ["none"] + все одиночные спеки + пресеты photo1..3
    """
    mode = (mode or "none").strip().lower()
    if mode == "none":
        return ["none"]
    if mode == "scan":
        return ["none"] + list(SCAN_PRESETS)
    if mode == "all":
        return ["none"] + list(AUGS) + list(PHOTO_PRESETS)
    raise ValueError(f"--augment: ожидалось none|scan|all, получено {mode!r}")
