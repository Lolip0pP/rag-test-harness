"""3.1/3.6: бинарный поиск максимального промпта для LLM (c=1).

Собирает промпт на ~N токенов (токенайзером харнесса), отправляет в
LiteLLM минимальную задачу («повтори число») и смотрит, принимает ли
модель такой контекст: HTTP 200 + непустой ответ → OK, ошибка о
context/length/token → FAIL. Бинарный поиск между --min и --max.

Результат пишется в limits.json (config.context_limit_tokens() читает
t_limit_tokens — по нему раннер помечает out_of_context). chars_per_token
пересчитывается из usage.prompt_tokens последнего успешного проба.

Запуск:  python tools/find_max_context.py [--min 8000] [--max 200000]
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests  # noqa: E402
import urllib3  # noqa: E402

import config  # noqa: E402
from client.tokenizer import estimate_tokens  # noqa: E402

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HEADERS = {"Content-Type": "application/json",
           "Authorization": f"Bearer {config.BEARER}"}

SYSTEM = "Ты повторяешь числа. Отвечай только числом."


def make_prompt(n_tokens: int) -> str:
    """Текст-заполнитель на ~n_tokens токенов + целевое число в конце."""
    filler = "разработчик "
    text = filler * max(1, int(n_tokens * 2.2))
    got, _ = estimate_tokens(text)
    if got > n_tokens * 1.1:
        text = text[:max(1, int(len(text) * (n_tokens / got)))]
    elif got < n_tokens * 0.9:
        text += filler * max(1, int((n_tokens - got) * 2.2))
    return f"{text}\nЧисло: 42 Повтори его."


def probe(n_tokens: int, timeout: int = 600) -> dict:
    """Один проб: {ok, http, error, prompt_tokens, prompt_chars, ms, ...}."""
    text = make_prompt(n_tokens)
    est, method = estimate_tokens(text)
    t0 = time.time()
    try:
        r = requests.post(
            f"{config.API_URL}/chat/completions",
            headers=HEADERS,
            json={"model": config.LLM,
                  "messages": [{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": text}],
                  "temperature": 0, "max_tokens": 2048},
            verify=config.VERIFY_SSL, timeout=timeout,
        )
        ms = round((time.time() - t0) * 1000)
        if r.status_code != 200:
            return {"ok": False, "http": r.status_code,
                    "error": f"HTTP {r.status_code}: {r.text[:200]}",
                    "est_tokens": est, "method": method, "ms": ms}
        j = r.json()
        msg = j["choices"][0]["message"]
        ans = (msg.get("content") or "").strip()
        usage = j.get("usage") or {}
        ok = ans != ""
        return {"ok": ok, "http": 200,
                "error": None if ok else "пустой ответ"
                                          f" (finish={j['choices'][0].get('finish_reason')})",
                "prompt_tokens": usage.get("prompt_tokens"),
                "prompt_chars": len(text),
                "est_tokens": est, "method": method, "ms": ms,
                "answer": ans[:60]}
    except Exception as e:
        return {"ok": False, "http": None,
                "error": f"{type(e).__name__}: {str(e)[:160]}",
                "est_tokens": est, "method": method,
                "ms": round((time.time() - t0) * 1000)}


def is_context_error(res: dict) -> bool:
    """Ошибка именно контекста/длины (а не транзитный сбой сети)."""
    if res["http"] == 200:
        e = res.get("error") or ""
        return "finish=length" in e
    e = (res.get("error") or "").lower()
    if res["http"] is None:
        return False  # сетевой сбой — не контекст
    return any(k in e for k in
               ("context", "length", "token", "maximum", "too long"))


def _write_limits(limit: int, probe_res: dict):
    out = {"t_limit_tokens": int(limit), "llm": config.LLM,
           "probed_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "probe_est_tokens": probe_res.get("est_tokens"),
           "probe_prompt_tokens": probe_res.get("prompt_tokens")}
    pt, pc = probe_res.get("prompt_tokens"), probe_res.get("prompt_chars")
    # только доверим chars_per_token, если значение правдоподобно для
    # смешанного текста (заполнитель из повторов даёт завышенный коэффициент)
    if pt and pc and pt > 0:
        cpt = pc / pt
        if 1.5 <= cpt <= 4.5:
            out["chars_per_token"] = round(cpt, 3)
            out["chars_per_token_src"] = "find_max_context: usage.prompt_tokens"
        else:
            out["chars_per_token_skipped"] = (
                f"{cpt:.2f} вне диапазона 1.5–4.5 (синтетический заполнитель)")
    config.LIMITS_FILE.write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Записал {config.LIMITS_FILE.name}: "
          f"{json.dumps(out, ensure_ascii=False)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=int, default=8000, dest="lo")
    ap.add_argument("--max", type=int, default=200000, dest="hi")
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    print(f"LLM: {config.LLM}")
    r_lo = probe(args.lo, args.timeout)
    print(f"[{args.lo:>8,}] {'OK' if r_lo['ok'] else 'FAIL'} "
          f"{r_lo.get('error') or ''}")
    if not r_lo["ok"]:
        print(f"min={args.lo} не проходит — модель не принимает даже его: "
              f"{r_lo['error']}")
        sys.exit(1)
    r_hi = probe(args.hi, args.timeout)
    print(f"[{args.hi:>8,}] {'OK' if r_hi['ok'] else 'FAIL'} "
          f"{r_hi.get('error') or ''}")

    lo, hi, last_ok = args.lo, args.hi, r_lo
    if r_hi["ok"]:
        hi2 = args.hi * 2
        r_hi2 = probe(hi2, args.timeout)
        print(f"[{hi2:>8,}] {'OK' if r_hi2['ok'] else 'FAIL'} "
              f"{r_hi2.get('error') or ''}")
        if r_hi2["ok"]:
            print(f"Итог: >= {hi2} токенов проходит (не исчерпан)")
            _write_limits(hi2, r_hi2)
            return
        hi = hi2

    it = 0
    while hi - lo > max(4000, int(args.hi * 0.02)):
        it += 1
        mid = (lo + hi) // 2
        r = probe(mid, args.timeout)
        print(f"[{mid:>8,}] {'OK' if r['ok'] else 'FAIL'} "
              f"{r.get('error') or ''} ({r['ms'] / 1000:.0f} с, проба {it})")
        if r["ok"]:
            lo, last_ok = mid, r
        elif is_context_error(r):
            hi = mid
        else:
            # транзитный сбой: один повтор, если снова сбой — стоп
            time.sleep(5)
            r = probe(mid, args.timeout)
            print(f"[{mid:>8,}] retry {'OK' if r['ok'] else 'FAIL'} "
                  f"{r.get('error') or ''}")
            if r["ok"]:
                lo, last_ok = mid, r
            else:
                print("Два сбоя подряд — останавливаюсь, беру текущий lo.")
                break

    print(f"\nИтог: t_limit_tokens = {lo}")
    _write_limits(lo, last_ok)


if __name__ == "__main__":
    main()