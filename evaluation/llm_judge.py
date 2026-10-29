"""3b. LLM-as-a-judge (модель из JUDGE_MODEL в .env; не зависит от LLM-решателя).

Оценивает accuracy / completeness / no_halluc (0, 0.5, 1) + verdict.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from client.litellm import chat_json  # noqa: E402
import config  # noqa: E402

SYSTEM = (
    "Ты — строгий независимый эксперт-оценщик ответов LLM на вопросы по "
    "документам. Оценивай только по эталонному ответу. Не выдумывай критерии."
)

PROMPT = """Оцени ответ системы на вопрос.

Вопрос: {question}
Эталонный ответ: {expected}
Фактический ответ: {answer}

Оцени по трём критериям (значения 0, 0.5 или 1):
- accuracy: точность — фактический ответ совпадает с эталоном по сути;
- completeness: полнота — раскрыты ли все части эталонного ответа;
- no_halluc: отсутствие выдуманных фактов, отсутствующих в эталоне/документе
  (1 — нет галлюцинаций, 0.5 — есть сомнения, 0 — грубые выдумки).

Верни СТРОГО JSON без пояснений:
{{"accuracy": 0|0.5|1, "completeness": 0|0.5|1, "no_halluc": 0|0.5|1,
  "verdict": "pass"|"partial"|"fail", "reason": "<одно предложение>"}}
"""


def judge(question: str, expected: str, answer: str) -> dict:
    """Возвращает {accuracy, completeness, no_halluc, verdict, reason}
    или {error: ...} при сбое."""
    try:
        res = chat_json(config.JUDGE_MODEL, PROMPT.format(
            question=question,
            expected=expected or "(нет эталона — оцени осмысленность)",
            answer=answer or "(пусто)",
        ), system=SYSTEM)
        out = {}
        for k in ("accuracy", "completeness", "no_halluc"):
            v = float(res.get(k, 0))
            out[k] = min(1.0, max(0.0, v))
        out["verdict"] = str(res.get("verdict", "fail")).lower()
        out["reason"] = str(res.get("reason", ""))[:300]
        return out
    except Exception as e:
        return {"accuracy": 0, "completeness": 0, "no_halluc": 0,
                "verdict": "error", "reason": f"{type(e).__name__}: {e}"[:200]}
