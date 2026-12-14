"""Единый логгер vision-bench (logging + stdout cp1251-safe)."""
from __future__ import annotations

import logging
import sys

# Windows: консоль cp1251 не печатает box-drawing/unicode из fitz
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)

log = logging.getLogger("vision_bench")
