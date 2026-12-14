"""Тесты compression_check."""
from vision_bench.compression_check import check_text, classify


def test_normal_text():
    """Разнообразный текст: ratio в 'normal' или 'low'."""
    # Разные слова, мало повторов -> ratio ~2-4
    text = ("The quick brown fox jumps over the lazy dog. Pack my box with "
            "five dozen liquor jugs. How vexingly quick daft zebras jump! "
            "The five boxing wizards jump quickly. Sphinx of black quartz, "
            "judge my vow. Bright vixens jump; dozy fowl qack.") * 3
    result = check_text(text)
    assert result.ratio > 0.5
    assert result.ratio < 6.0  # не должен быть 'suspicious'/'strong'


def test_repeated_text():
    """Повторяющийся блок: ratio > 6.0 (suspicious/strong)."""
    text = "AB" * 5000
    result = check_text(text)
    assert result.ratio > 6.0
    assert result.category in ("suspicious", "strong")


def test_empty():
    result = check_text("")
    assert result.category == "empty"
    assert result.ratio == 0.0


def test_classify():
    """classify() требует text_len >= 10, иначе 'empty'."""
    assert classify(0.0, 5) == "empty"
    assert classify(2.0, 100) == "normal"
    assert classify(7.0, 100) == "suspicious"
    assert classify(9.0, 100) == "strong"
