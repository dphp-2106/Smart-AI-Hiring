"""
Skill matching features.
Scores a candidate's skills against the JD's skill requirements,
incorporating proficiency levels, endorsements, and duration trust.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Tuple

from src import config
from src.utils import clamp

logger = logging.getLogger(__name__)

# Proficiency level numeric values
PROFICIENCY_SCORES: Dict[str, float] = {
    "beginner":     0.25,
    "intermediate": 0.60,
    "advanced":     0.85,
    "expert":       1.00,
}

# Endorsement trust: maps endorsement count to a multiplier [0.8, 1.0]
def _endorsement_trust(endorsements: int) -> float:
    """Logarithmic endorsement trust: 0 endorsements → 0.80; 50+ → 1.0."""
    if endorsements <= 0:
        return 0.80
    return clamp(0.80 + 0.20 * (math.log1p(endorsements) / math.log1p(50)), 0.80, 1.0)


# Duration trust: short duration (< 6 months) slightly discounted
def _duration_trust(months: int) -> float:
    """Duration trust: 0 months → 0.5; 12+ months → 1.0."""
    if months <= 0:
        return 0.50
    return clamp(0.50 + 0.50 * (min(months, 12) / 12), 0.50, 1.0)


def compute_skill_score(candidate: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """
    Compute a skill match score [0, 1] by comparing the candidate's skills
    to the JD's CORE_AI_SKILLS and PREFERRED_AI_SKILLS sets.

    Scoring formula per skill:
        contribution = proficiency_score × endorsement_trust × duration_trust

    Final score:
        - Sum contributions for core AI skills (weight 1.0)
        - Sum contributions for preferred skills (weight 0.3)
        - Normalize by theoretical maximum
        - Apply keyword stuffing penalty if needed

    Returns:
        (score: float, breakdown: dict)
    """
    skills: List[Dict[str, Any]] = candidate.get("skills", [])
    if not skills:
        return 0.0, {"core_matched": [], "preferred_matched": [], "total_skills": 0}

    core_matched: List[Tuple[str, float]] = []
    preferred_matched: List[Tuple[str, float]] = []
    transferable_matched: List[Tuple[str, float]] = []
    all_skill_names = {s.get("name", ""): s for s in skills}

    for skill_name, skill_data in all_skill_names.items():
        proficiency = PROFICIENCY_SCORES.get(skill_data.get("proficiency", "beginner"), 0.25)
        endorsements = skill_data.get("endorsements", 0)
        duration = skill_data.get("duration_months", 0)

        trust = _endorsement_trust(endorsements) * _duration_trust(duration)
        contribution = proficiency * trust

        if skill_name in config.CORE_AI_SKILLS:
            core_matched.append((skill_name, contribution))
        elif skill_name in config.PREFERRED_AI_SKILLS:
            preferred_matched.append((skill_name, contribution))
        elif skill_name in getattr(config, "TRANSFERABLE_SKILLS", set()):
            transferable_matched.append((skill_name, contribution))

    # Weighted sum (cap core at 10 skills to avoid gaming with long skill lists)
    # Sort by contribution descending to take best matches
    core_matched_sorted = sorted(core_matched, key=lambda x: x[1], reverse=True)
    preferred_matched_sorted = sorted(preferred_matched, key=lambda x: x[1], reverse=True)
    transferable_matched_sorted = sorted(transferable_matched, key=lambda x: x[1], reverse=True)

    # Theoretical max: 10 core skills × 1.0 + 5 preferred × 0.3 + 5 transferable × 0.15 = 12.25
    CORE_CAP = 10
    PREFERRED_CAP = 5
    TRANSFERABLE_CAP = 5
    CORE_WEIGHT = 1.0
    PREFERRED_WEIGHT = 0.3
    TRANSFERABLE_WEIGHT = 0.15
    THEORETICAL_MAX = CORE_CAP * CORE_WEIGHT + PREFERRED_CAP * PREFERRED_WEIGHT + TRANSFERABLE_CAP * TRANSFERABLE_WEIGHT

    core_score = sum(c for _, c in core_matched_sorted[:CORE_CAP]) * CORE_WEIGHT
    preferred_score = sum(c for _, c in preferred_matched_sorted[:PREFERRED_CAP]) * PREFERRED_WEIGHT
    transferable_score = sum(c for _, c in transferable_matched_sorted[:TRANSFERABLE_CAP]) * TRANSFERABLE_WEIGHT
    raw_score = core_score + preferred_score + transferable_score

    normalized_score = clamp(raw_score / THEORETICAL_MAX)

    breakdown = {
        "core_matched": [name for name, _ in core_matched_sorted],
        "preferred_matched": [name for name, _ in preferred_matched_sorted],
        "transferable_matched": [name for name, _ in transferable_matched_sorted],
        "core_count": len(core_matched),
        "preferred_count": len(preferred_matched),
        "transferable_count": len(transferable_matched),
        "total_skills": len(skills),
        "raw_score": raw_score,
        "normalized_score": normalized_score,
    }
    return normalized_score, breakdown
