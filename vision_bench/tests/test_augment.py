"""Тесты модуля аугментаций (блок A2): детерминизм, все спеки, режимы."""
import io

import pytest
from PIL import Image

from vision_bench import augment, render


def _png(w=400, h=300, color="white") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def test_seed_rng_deterministic():
    r1, r2 = augment.seed_rng("F", 1, 150, "gauss12"), \
        augment.seed_rng("F", 1, 150, "gauss12")
    assert [r1.random() for _ in range(5)] == [r2.random() for _ in range(5)]
    r3 = augment.seed_rng("F", 1, 150, "jpeg30")
    assert [r1.random() for _ in range(5)] != [r3.random() for _ in range(5)]


def test_all_specs_apply_without_error():
    png = _png()
    specs = set(augment.variants_for_mode("scan")
                + augment.variants_for_mode("all"))
    assert "none" in specs
    for spec in specs - {"none"}:
        out = augment.apply_png(png, spec, seed=("F", 1, 150, spec))
        img = Image.open(io.BytesIO(out))
        assert img.mode == "RGB" and img.size[0] > 0 and img.size[1] > 0


def test_determinism_same_seed_and_differs_across_seeds():
    png = _png()
    a = augment.apply_png(png, "gauss12", seed=("X", 1, 150, "gauss12"))
    b = augment.apply_png(png, "gauss12", seed=("X", 1, 150, "gauss12"))
    c = augment.apply_png(png, "gauss12", seed=("Y", 1, 150, "gauss12"))
    assert a == b
    assert a != c


def test_jpeg_quality_orders_file_size():
    # шумная картинка: jpeg30 должен сжаться сильнее jpeg90
    png = augment.apply_png(_png(), "gauss12", seed=("Q", 1))
    q30 = augment.apply_png(png, "jpeg30", seed=("Q", 2))
    q90 = augment.apply_png(png, "jpeg90", seed=("Q", 3))
    assert len(q30) < len(q90)


def test_variants_for_mode():
    assert augment.variants_for_mode("none") == ["none"]
    assert augment.variants_for_mode(None) == ["none"]
    assert augment.variants_for_mode("scan") == \
        ["none", "scan_l1", "scan_l2", "scan_l3"]
    vall = augment.variants_for_mode("all")
    assert vall[0] == "none"
    for must in ("jpeg30", "jpeg60", "jpeg90", "gauss6", "gauss25",
                 "rotate-3", "rotate3", "skew2", "crop5", "gray",
                 "contrast30", "photo3", "boxblur2"):
        assert must in vall, must
    with pytest.raises(ValueError):
        augment.variants_for_mode("bogus")


def test_apply_spec_unknown_raises():
    with pytest.raises(KeyError):
        augment.apply_spec(Image.new("RGB", (10, 10)), "nope")


def test_apply_none_returns_comparable_image():
    png = _png()
    out = augment.apply_png(png, "none", seed=("F", 1))
    assert Image.open(io.BytesIO(out)).size == (400, 300)


_PDF = (__import__("pathlib").Path(__file__).parent.parent.parent
        / "ground_truth" / "vision_docs" / "V3-S1.pdf")


def test_augment_on_real_rendered_page():
    """Аугментация живого рендера: валидный PNG, байты меняются."""
    if not _PDF.exists():
        return
    png = list(render.render_pdf_streaming(_PDF.read_bytes(), dpi=100))[0][1]
    for spec in ("scan_l1", "scan_l2", "scan_l3", "jpeg60", "gray"):
        out = augment.apply_png(png, spec, seed=("V3-S1", 1, 100, spec))
        assert out != png, spec
        Image.open(io.BytesIO(out)).verify()
