"""Общие помощники для спеков тестовых документов."""

COMPANY = "Корпорация «Северный Альянс»"


def F(fid, q_type, label, value, question, expected, expected_type, loc="", compute=None):
    """Создаёт seed-факт: метка/значение в документе + вопрос/эталонный ответ."""
    return {
        "fact_id": fid,
        "q_type": q_type,
        "label": label,
        "value": value,
        "question": question,
        "expected": expected,
        "expected_type": expected_type,
        "loc": loc,
        "compute": compute,
    }
