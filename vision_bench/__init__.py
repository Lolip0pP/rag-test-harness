"""Vision-bench: сравнение качества распознавания картинок и текста в PDF.

Две модели на одной паре PNG-страниц:
  * Nemotron (TASK_PROMPT, parse <predict_*> → markdown)
  * Qwen3.8  (FALLBACK_PROMPT → markdown)

Отдельный бенчмарк от RAG-харнесса (текстовый пайплайн через OpenWebUI).
Переиспользует exact_match и стат-методики из ../evaluation/.
"""
