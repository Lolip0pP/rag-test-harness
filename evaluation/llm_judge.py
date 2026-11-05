"""3b. LLM-as-a-judge (JUDGE_MODEL из .env; ДРУГАЯ модель, чем решатель).

По каждой паре вердикт correct / partial / wrong / abstain.
Судья видит: вопрос, эталон, фактический ответ и контекст, реально
отправленный решателю (сниппет context_snippet из записи прогона) —
для проверки, опирается ли ответ на предоставленный контекст.

no_halluc из композита удалён (план 1.5): галлюцинации уже накрываются
вердиктами wrong/abstain, а отдельный скорер только размывал решение.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from client.litellm import chat_json  # noqa: E402
import config  # noqa: E402

SYSTEM = (
    "Ты — строгий независимый эксперт-оценщик ответов LLM на вопросы по "
    "документам. Оценивай только по эталонному ответу и контексту. "
    "Не выдумывай критерии."
)

PROMPT = """Оцени ответ системы на вопрос.

Вопрос: {question}
Эталонный ответ: {expected}
Фактический ответ: {answer}
{context_block}
Вердикт — ровно один:
- "correct" — ответ совпадает с эталоном по сути (для чисел — то же "
"число с точностью до округления и единиц);
- "partial" — ответ частично верен (направлен верно, но неполный или с "
"существенной неточностью);
- "wrong" — ответ неверен, в т.ч. выдуманные факты, которых нет в "
"контексте и эталоне;
- "abstain" — система отказалась отвечать или ответ отсутствует/пусто.

ПЕРЕД вердиктом выполни:
1. Если ответ В ЦЕЛОМ формула отказа («не могу ответить», «невозможно
определить/установить/ответить», «данные отсутствуют», «информации
недостаточно», «Ответ: невозможно определить» и т.п.) — verdict = "abstain",
даже если при этом перечислены частично найденные данные. НЕ ставь "wrong"
за то, что в отказе нет эталонного значения.
2. Если ответ содержит вычисления (сумма, разность), СЧИСЛИ их сам.
Если итоговое число совпадает с эталоном — verdict = "correct", даже если
пояснение к вычислениям неполное.
3. Если ответ (в частности после маркера «Ответ:») содержит точное
совпадение с эталоном (число/значение), а пояснение частично неточно —
verdict = "correct" или "partial", но НЕ "wrong".

Верни СТРОГО JSON без пояснений:
{{"verdict": "correct"|"partial"|"wrong"|"abstain",
  "accuracy": 0|0.5|1, "reason": "<одно предложение>"}}
"""

VERDICTS = ("correct", "partial", "wrong", "abstain")


def _context_block(context: str) -> str:
    if not context:
        return "(контекст не сохранён — оцени по эталону)"
    return f"Контекст, отправленный решателю (фрагмент):\n{context}\n"


def judge(question: str, expected: str, answer: str,
          context: str = "", attempts: int = 3) -> dict:
    """Возвращает {verdict, accuracy, reason} или {verdict: 'error', ...}.
    Ретраи 1..attempts с бэкоффом: транзиентные таймауты/лимиты LiteLLM
    не должны попадать в метрику как wrong (12.03.2026)."""
    import time
    last = "unknown"
    for i in range(attempts):
        try:
            res = chat_json(config.JUDGE_MODEL, PROMPT.format(
                question=question,
                expected=expected or "(нет эталона — оцени осмысленность)",
                answer=answer or "(пусто)",
                context_block=_context_block(context or ""),
            ), system=SYSTEM)
            v = str(res.get("verdict", "wrong")).strip().lower()
            if v not in VERDICTS:
                v = "wrong"
            try:
                acc = min(1.0, max(0.0, float(res.get("accuracy", 0))))
            except (TypeError, ValueError):
                acc = {"correct": 1.0, "partial": 0.5}.get(v, 0.0)
            return {"verdict": v, "accuracy": acc,
                    "reason": str(res.get("reason", ""))[:300]}
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            if i < attempts - 1:
                time.sleep(2 ** i * 2)
    return {"verdict": "error", "accuracy": 0,
            "reason": f"[после {attempts} попыток] {last}"[:300]}
