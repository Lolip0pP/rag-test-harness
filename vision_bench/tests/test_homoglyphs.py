"""M11: нормализация омоглифов кириллица/латиница (evaluation/homoglyphs.py).

Ключевые свойства: контекстная эвристика «не порти текст» (L1 ран /
L2 блоб / L3 априор документа), симметричность (эталон и ответ фолдятся
одной функцией), идемпотентность, выключатель VISION_HOMOGLYPH_NORM.
"""
from vision_bench.evaluation import exact_match
from vision_bench.evaluation.homoglyphs import fold_homoglyphs


# --- L1: ран из нескольких букв ------------------------------------------

def test_l1_cyr_word_with_latin_glitch():
    # латинская e внутри кириллического слова → фолд к кириллице
    assert fold_homoglyphs("Номeр") == "Номер"


def test_l1_latin_word_with_cyr_glitch():
    # кириллические М,А,О внутри латинского слова → фолд к латинице
    assert fold_homoglyphs("МАRICO") == "MARICO"


def test_l1_latin_run_not_touched_on_cyr_page():
    # «RU» — латинский ран (голос U = 1.0 > R = 0.5) → не портим
    assert fold_homoglyphs("RU-номер") == "RU-номер"


def test_l1_non_homoglyph_letter_stays():
    # «r» — НЕ гомоглиф (нет кириллического двойника в таблице):
    # голоса 4×0.5 кириллица против 1.0 латиница → кириллица,
    # спорные остаются кириллицей, r не трогаем (текст не портим)
    assert fold_homoglyphs("Номеr") == "Номеr"


def test_pure_latin_token_untouched_on_cyr_page():
    assert fold_homoglyphs("Отчёт по счетам Limited за 2024") == \
        "Отчёт по счетам Limited за 2024"


# --- L2: одиночный спорный символ + блоб ----------------------------------

def test_l2_lone_amb_in_doc_number():
    # живой случай S6-F1: одинокая H среди цифр на кириллической странице
    # (априор документа — кириллица по недвусмысленным буквам)
    assert fold_homoglyphs(
        "Реквизиты: 0098-H/2024, рассмотрено комиссией.") == \
        "Реквизиты: 0098-Н/2024, рассмотрено комиссией."


def test_l2_lone_amb_no_context_stays():
    # изолированный «H» без контекста и без априора — не трогаем
    assert fold_homoglyphs("H") == "H"


def test_l2_explicit_doc_prior():
    # априор документа переопределяет L3
    assert fold_homoglyphs("H", doc_prior="cyr") == "Н"
    assert fold_homoglyphs("Н", doc_prior="lat") == "H"


def test_l2_blob_cyr_context():
    # недвусмысленная кириллица в соседнем токене той же строки
    # («г» в «Рег») задаёт скрипт для спорного символа в номере
    assert fold_homoglyphs("Рег. № 0098-X/2024, отчёт") == \
        "Рег. № 0098-Х/2024, отчёт"


# --- L3: априор документа --------------------------------------------------

def test_l3_doc_prior_applies_when_run_and_blob_tied():
    # «АA»: 0.5 vs 0.5, блоб пуст → априор кириллического документа
    text = "Договор АA от 2024 года"
    assert fold_homoglyphs(text) == "Договор АА от 2024 года"


def test_l3_no_prior_leaves_tied_run():
    # двуязычный вакуум: априор не определён → не трогаем
    assert fold_homoglyphs("АA") == "АA"


# --- Общие свойства ---------------------------------------------------------

def test_idempotent():
    for s in ("Номeр", "МАRICO", "0098-H/2024", "RU-номер", "Номеr"):
        once = fold_homoglyphs(s)
        assert fold_homoglyphs(once) == once


def test_no_ambiguous_chars_is_noop():
    assert fold_homoglyphs("Привет, мир! 12345") == "Привет, мир! 12345"
    assert fold_homoglyphs("") == ""


def test_digits_and_fractions_not_touched():
    # ловушка M1: «¼» и числа не должны пострадать
    assert fold_homoglyphs("¼ и 1 234 567") == "¼ и 1 234 567"


# --- Интеграция с exact_match ------------------------------------------------

def test_match_text_s6f1_regression():
    # живой промах A6-b: Nemotron выдал «0098-H/2024» вместо «0098-Н/2024»
    answer = ("Реквизиты дела: номер 0098-H/2024, регистрация "
              "в комиссией по делам.")
    assert exact_match.match_text("0098-Н/2024", answer) is True


def test_match_text_rescued_flag():
    # латинская «o» внутри кириллического слова: спасает только фолд
    answer = "Резoлюция совета от 2024 года"
    hit, rescued = exact_match.match_text_diag("Резолюция", answer)
    assert hit is True
    assert rescued is True


def test_match_text_no_rescue_without_homoglyphs():
    hit, rescued = exact_match.match_text_diag("номер договора",
                                               "номер договора указан")
    assert hit is True
    assert rescued is False


def test_match_text_miss_stays_miss():
    hit, rescued = exact_match.match_text_diag("Резолюция", "Протокол")
    assert hit is False
    assert rescued is False


def test_toggle_disables_fold(monkeypatch):
    monkeypatch.setattr(exact_match, "HOMOGLYPH_NORM", False)
    try:
        assert exact_match.match_text("Резолюция",
                                      "Резoлюция совета") is False
        # norm_text с явным fold=True работает даже при выключенном флаге
        folded = exact_match.norm_text("Резoлюция", fold=True)
        assert folded == "резолюция"
    finally:
        monkeypatch.setattr(exact_match, "HOMOGLYPH_NORM", True)


def test_fact_present_diag_text_rescue():
    from vision_bench.evaluation.exact_match import fact_present_diag
    hit, rescued = fact_present_diag("Резолюция", "text",
                                     "Резoлюция совета от 2024 года")
    assert hit == 1
    assert rescued is True


def test_fact_present_diag_numeric_never_rescued():
    from vision_bench.evaluation.exact_match import fact_present_diag
    hit, rescued = fact_present_diag("1 234 567", "numeric",
                                     "Сумма: 1 234 567 руб.")
    assert hit == 1
    assert rescued is False
