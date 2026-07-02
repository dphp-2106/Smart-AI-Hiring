"""
Utility helpers: date parsing, normalization, logging setup.
"""
from __future__ import annotations

import logging
import sys
from datetime import date, datetime
from typing import Optional


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure structured console logging and return root logger."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )
    return logging.getLogger("redrob_ranker")


def parse_date(date_str: Optional[str]) -> Optional[date]:
    """Parse ISO date string to date object; returns None on failure."""
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def days_since(d: Optional[date], reference: Optional[date] = None) -> int:
    """Days between d and reference (default: today). Returns -1 if d is None."""
    if d is None:
        return -1
    ref = reference or date.today()
    return (ref - d).days


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp value to [lo, hi]."""
    return max(lo, min(hi, value))


def normalize_title(title: str) -> str:
    """Lowercase-strip-normalize a job title."""
    return title.strip().lower()


def normalize_company(company: str) -> str:
    """Normalize company name for lookup."""
    return company.strip().lower()


def sigmoid(x: float, scale: float = 1.0) -> float:
    """Standard sigmoid; scale shrinks/expands the active range."""
    import math
    return 1.0 / (1.0 + math.exp(-scale * x))
