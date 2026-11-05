"""Оценка числа токенов извлечённого текста (D3).

Каскад методов (метод фиксируется в записи как token_method):
  1. chars_per_token из limits.json — калиброванный коэффициент:
     tools/calibrate_tokens.py пересчитывает его из usage.prompt_tokens
     прошлых прогонов full_context (±5 % к реальным токенам решателя);
  2. transformers.AutoTokenizer (опциональная зависимость, при наличии) —
     настоящий токенайзер семейства Qwen;
  3. fallback chars/2.5 (консервативно для кириллицы: завышает оценку,
     т.е. лучше раньше перейти в out_of_context, чем упасть в OOM).
"""
import logging
import os
import re

# HuggingFace: ограничиваем таймауты загрузки (иначе ретраи вешают тесты
# и прогоны при плохом сетевом доступе)
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "10")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")

import config

log = logging.getLogger("tokenizer")

_FALLBACK_CPT = 2.5
_th = None  # ленивый AutoTokenizer


def _auto_tokenizer():
    global _th
    if _th is not None:
        return _th or None
    try:
        from transformers import AutoTokenizer
        # LLM вида "NESTLE/Qwen3.8-27B-FP8" -> базовый tokenizer Qwen3
        m = re.search(r"qwen(\d)", (config.LLM or ""), re.IGNORECASE)
        name = f"Qwen/Qwen{m.group(1)}-32B" if m else "Qwen/Qwen2.5-7B"
        # Hermetic: сначала только локальный кэш; скачивание — только явно
        # (env ALLOW_TOKENIZER_DOWNLOAD=1), иначе первый запуск при плохом
        # доступе к HF вешает тесты/прогоны на десятки секунд.
        # Однократная предзагрузка в кэш:
        #   python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('Qwen/Qwen3-32B')"
        allow_net = os.getenv("ALLOW_TOKENIZER_DOWNLOAD") == "1"
        _th = AutoTokenizer.from_pretrained(
            name, trust_remote_code=True, local_files_only=not allow_net)
        log.info("tokenizer: AutoTokenizer %s (local)", name)
    except Exception as e:
        log.warning("AutoTokenizer недоступен (%s) — chars/токен из limits/fallback",
                    e)
        _th = False
    return _th or None


def estimate_tokens(text: str) -> tuple:
    """Возвращает (n_tokens, method). text может быть '' -> (0, ...)."""
    if not text:
        return 0, "empty"
    cpt = getattr(config._LIMITS, "get", lambda k, d=None: None)(
        "chars_per_token")
    if isinstance(cpt, (int, float)) and cpt > 0:
        return int(len(text) / cpt), "chars_per_token=%.2f (limits.json)" % cpt
    tk = _auto_tokenizer()
    if tk is not None:
        try:
            return len(tk.encode(text)), "autotokenizer"
        except Exception as e:
            log.warning("encode упал (%s) — chars/токен", e)
    return int(len(text) / _FALLBACK_CPT), "chars/2.5 (fallback)"
