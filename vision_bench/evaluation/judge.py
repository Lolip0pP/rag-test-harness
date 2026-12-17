"""LLM-as-a-Judge для промахов exact_match (presence-судья).

В отличие от ../evaluation/llm_judge.py (вердикт correct/wrong по ответу
решателя), здесь вопрос — «извлечён ли эталонный факт в Markdown страницы».
Детерминированный exact_match остаётся первичной метрикой; судья включается
флагом --judge и вызывается ТОЛЬКО для промахов выбранных категорий
(по умолчанию chart/image — там exact match ненадёжен: значение на месте,
но сопоставлено не тому объекту, либо формат извлечения иной).

Модель судьи (resolve_judge_model):
  1. Предпочтение — PREFERRED_JUDGE_MODEL (CLOUD/GLM-5.3-Flash),
     если она есть в каталоге LiteLLM (GET /v1/models).
  2. Если недоступна — fallback на JUDGE_MODEL (NESTLE/Qwen3.6) ТОЛЬКО
     с явным подтверждением пользователя в консоли [y/N]; для CI/ночных
     прогонов — env VISION_JUDGE_ALLOW_FALLBACK=1.
  3. Отказ пользователя -> судья отключён (exact match продолжает работать).

Клиент — client.litellm.chat_json (переиспользуем RAG-харнесс).
Ретраи с бэкоффом: транзиентные таймауты/лимиты LiteLLM не должны менять
метрику (паттерн ../evaluation/llm_judge.py).
"""
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # корень репо

from client.litellm import chat_json  # noqa: E402
import config as root_config  # noqa: E402
from vision_bench import config  # noqa: E402

SYSTEM = (
    "Ты — строгий независимый эксперт-оценщик качества извлечения содержимого "
    "документа из изображения. Оценивай только по эталонному факту и "
    "извлечённому тексту. Не выдумывай критерии."
)

PROMPT = """Проверь, извлечён ли эталонный факт из изображения страницы.

Что искать (вопрос): {question}
Эталонный факт: {expected}

Извлечённый Markdown страницы:
---
{answer}
---

Считай факт ИЗВЛЕЧЁННЫМ (present=true), только если в Markdown присутствует
именно это значение (для чисел — то же число с точностью до формата записи и
единиц), причём отнесено к тому же объекту/показателю, что и в вопросе.
Значение, приписанное другой строке/категории/серии графика, извлечённым
НЕ считается (present=false). Если значения в Markdown нет вовсе —
present=false. Не додумывай.

Верни СТРОГО JSON без пояснений:
{{"present": true|false, "reason": "<одно предложение>"}}
"""

_resolved_model = None  # кэш разрешения модели (один вопрос за процесс)


def reset_judge_cache():
    """Сброс кэша resolve_judge_model (для тестов/повторного разрешения)."""
    global _resolved_model
    _resolved_model = None


def judge_available(model: str, timeout: float = 15.0) -> bool:
    """Есть ли модель в каталоге LiteLLM (GET /v1/models)?

    Сетевая ошибка трактуется как «недоступна» (не роняет прогон)."""
    try:
        r = requests.get(
            f"{root_config.API_URL}/models",
            headers={"Authorization": f"Bearer {root_config.BEARER}"},
            verify=root_config.VERIFY_SSL,
            timeout=timeout,
        )
        r.raise_for_status()
        ids = [m.get("id") for m in (r.json().get("data") or [])]
        return model in ids
    except (requests.RequestException, ValueError):
        return False


def resolve_judge_model(preferred: str = None, interactive: bool = True,
                        _input=None):
    """Разрешение модели судьи. Возвращает имя модели или None (отключена).

    Порядок:
      1. preferred (дефолт CLOUD/GLM-5.3-Flash) — если доступна в каталоге.
      2. Fallback на JUDGE_MODEL (Qwen3.6):
         - env VISION_JUDGE_ALLOW_FALLBACK=1 -> без вопроса (CI);
         - иначе явное подтверждение в консоли [y/N];
         - отказ / неинтерактивный режим без env -> None (судья отключён).
    Результат кэшируется на процесс (один вопрос за прогон).
    """
    global _resolved_model
    if _resolved_model is not None:
        return _resolved_model
    preferred = preferred or config.PREFERRED_JUDGE_MODEL
    fallback = root_config.JUDGE_MODEL
    _input = _input or input

    if judge_available(preferred):
        print(f"  JUDGE: {preferred} доступна — используем её.")
        _resolved_model = preferred
        return _resolved_model

    print(f"  JUDGE: {preferred} недоступна в каталоге LiteLLM.")
    use_fallback = False
    if config.JUDGE_FALLBACK_AUTO:
        print(f"  JUDGE: VISION_JUDGE_ALLOW_FALLBACK=1 — "
              f"fallback на {fallback} без подтверждения.")
        use_fallback = True
    elif interactive:
        try:
            ans = _input(f"  JUDGE: использовать fallback {fallback}? "
                         f"[y/N] ").strip().lower()
        except (EOFError, OSError):
            ans = ""
        use_fallback = ans in ("y", "yes", "д", "да")
    else:
        print("  JUDGE: неинтерактивный режим без подтверждения — "
              "судья отключён.")

    _resolved_model = fallback if use_fallback else None
    if _resolved_model is None:
        print("  JUDGE: судья отключён (продолжаем с точным exact match).")
    return _resolved_model


def judge_present(question: str, expected: str, answer: str,
                  attempts: int = 3, model: str = None) -> dict:
    """Возвращает {present: bool, reason: str}.

    model=None -> разрешается через resolve_judge_model() (один раз за
    процесс). Ошибка судьи (после ретраев) -> present=False (fail-visible:
    не превращаем сбой инфраструктуры в «успех»)."""
    model = model or resolve_judge_model()
    if not model:
        return {"present": False, "reason": "[judge disabled: модель не выбрана]"}
    last = "unknown"
    for i in range(attempts):
        try:
            res = chat_json(
                model,
                PROMPT.format(
                    question=question or "(не задан)",
                    expected=expected or "(не задан)",
                    answer=(answer or "(пусто)")[:6000],
                ),
                system=SYSTEM,
            )
            return {"present": bool(res.get("present")),
                    "reason": str(res.get("reason", ""))[:300]}
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            if i < attempts - 1:
                time.sleep(2 ** i * 2)
    return {"present": False,
            "reason": f"[judge error после {attempts} попыток] {last}"[:300]}
