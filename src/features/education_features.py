"""
Education quality features.
Scores institution prestige, field relevance, and degree level.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

from src.utils import clamp

logger = logging.getLogger(__name__)

# Institution tier scores
TIER_SCORES: Dict[str, float] = {
    "tier_1": 1.0,
    "tier_2": 0.75,
    "tier_3": 0.50,
    "tier_4": 0.30,
    "unknown": 0.40,
}

# Degree relevance to AI/ML roles
RELEVANT_FIELDS: frozenset = frozenset({
    "computer science", "cs", "artificial intelligence", "machine learning",
    "data science", "information technology", "software engineering",
    "electronics", "electrical engineering", "mathematics", "statistics",
    "applied mathematics", "computational science", "information systems",
    "computer engineering", "neural networks",
})

ADJACENT_FIELDS: frozenset = frozenset({
    "physics", "mechanical engineering", "chemical engineering",
    "industrial engineering", "bioinformatics", "operations research",
})

# Degree level scores
DEGREE_SCORES: Dict[str, float] = {
    "b.tech": 0.80, "b.e.": 0.80, "b.sc": 0.60, "b.s.": 0.70,
    "m.tech": 0.90, "m.e.": 0.90, "m.sc": 0.80, "m.s.": 0.85,
    "mba": 0.50,  # MBA is neutral for AI engineering
    "ph.d": 1.00, "phd": 1.00,
    "b.a.": 0.40, "m.a.": 0.50,
}


def _get_degree_score(degree: str) -> float:
    """Map degree string to a relevance score."""
    deg_lower = degree.lower().strip()
    for key, score in DEGREE_SCORES.items():
        if key in deg_lower:
            return score
    return 0.50  # default


def _get_field_score(field: str) -> float:
    """Score field of study relevance."""
    field_lower = field.lower().strip()
    if any(rel in field_lower for rel in RELEVANT_FIELDS):
        return 1.0
    if any(adj in field_lower for adj in ADJACENT_FIELDS):
        return 0.60
    return 0.30


def compute_education_score(candidate: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """
    Compute an education score [0, 1].

    Uses the best education entry (usually most recent/highest degree).

    Score = 0.40 × tier_score + 0.35 × field_score + 0.25 × degree_score
    """
    education: List[Dict[str, Any]] = candidate.get("education", [])
    if not education:
        return 0.30, {"education_entries": 0, "education_score": 0.30}

    best_score = 0.0
    best_details: Dict[str, Any] = {}

    for entry in education:
        tier = entry.get("tier", "unknown")
        field = entry.get("field_of_study", "")
        degree = entry.get("degree", "")

        tier_score = TIER_SCORES.get(tier, 0.40)
        field_score = _get_field_score(field)
        degree_score = _get_degree_score(degree)

        entry_score = 0.40 * tier_score + 0.35 * field_score + 0.25 * degree_score
        entry_score = clamp(entry_score)

        if entry_score > best_score:
            best_score = entry_score
            best_details = {
                "institution": entry.get("institution", ""),
                "degree": degree,
                "field": field,
                "tier": tier,
                "tier_score": tier_score,
                "field_score": field_score,
                "degree_score": degree_score,
            }

    best_details["education_score"] = best_score
    best_details["education_entries"] = len(education)
    return best_score, best_details
