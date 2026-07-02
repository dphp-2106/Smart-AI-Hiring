"""
Core scoring engine.
Aggregates all feature scores into a final candidate score using
the weight configuration defined in src/config.py.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src import config
from src.utils import clamp
from src.features.skill_features import compute_skill_score
from src.features.experience_features import (
    compute_title_relevance_score,
    compute_experience_quality_score,
)
from src.features.education_features import compute_education_score
from src.features.behavioral_features import compute_behavioral_score
from src.features.location_features import compute_location_penalty
from src.features.adversarial_features import compute_adversarial_penalty
from src.features.text_features import compute_text_score_from_embedding

logger = logging.getLogger(__name__)


@dataclass
class CandidateScore:
    """Full scoring result for a single candidate."""
    candidate_id: str
    final_score: float
    # Component scores
    title_score: float = 0.0
    skill_score: float = 0.0
    experience_score: float = 0.0
    text_score: float = 0.0
    behavioral_score: float = 0.0
    education_score: float = 0.0
    location_score: float = 0.0
    # Penalty info
    adversarial_penalty: float = 1.0
    adversarial_flags: Dict[str, Any] = field(default_factory=dict)
    # Breakdown for explainability
    breakdown: Dict[str, Any] = field(default_factory=dict)


def score_candidate(
    candidate: Dict[str, Any],
    candidate_embedding: Optional[np.ndarray] = None,
    jd_embedding: Optional[np.ndarray] = None,
) -> CandidateScore:
    """
    Score a single candidate against the JD.

    Pipeline:
    1. Compute adversarial penalty (honeypot/stuffer detection)
    2. Compute all feature scores independently
    3. Combine using config.SCORE_WEIGHTS
    4. Apply adversarial penalty multiplier

    Args:
        candidate: Raw candidate dict from JSONL
        candidate_embedding: Pre-computed embedding (optional; falls back to direct)
        jd_embedding: JD embedding (required if candidate_embedding provided)

    Returns:
        CandidateScore with full breakdown
    """
    cid = candidate.get("candidate_id", "UNKNOWN")

    # ── Step 1: Compute additive component scores ─────────────────────────────
    title_score, title_bd = compute_title_relevance_score(candidate)
    skill_score, skill_bd = compute_skill_score(candidate)
    exp_score, exp_bd = compute_experience_quality_score(candidate)
    edu_score, edu_bd = compute_education_score(candidate)
    beh_score, beh_bd = compute_behavioral_score(candidate)

    # Text similarity score
    if candidate_embedding is not None and jd_embedding is not None:
        txt_score = compute_text_score_from_embedding(candidate_embedding, jd_embedding)
        txt_breakdown = {"text_score": txt_score, "source": "precomputed_embedding"}
    else:
        # Skip per-candidate model inference; use neutral score (0.50)
        # When use_embeddings=False is set in ranker.py, this is intentional
        txt_score = 0.50
        txt_breakdown = {"text_score": txt_score, "source": "neutral_fallback"}

    # ── Step 3: Weighted combination ──────────────────────────────────────────
    w = config.SCORE_WEIGHTS
    base_score = (
        w.get("title_relevance", 0) * title_score +
        w.get("skill_match", 0) * skill_score +
        w.get("experience_quality", 0) * exp_score +
        w.get("education", 0) * edu_score +
        w.get("behavioral", 0) * beh_score +
        w.get("text_similarity", 0) * txt_score
    )

    # ── Step 4: Apply penalties (including Location R4) ───────────────────────
    final_score = base_score
    
    # Adversarial
    adv_penalty, adv_flags = compute_adversarial_penalty(candidate)
    final_score *= adv_penalty

    # Location
    loc_multiplier, loc_bd = compute_location_penalty(candidate)
    final_score *= loc_multiplier

    final_score = clamp(final_score)

    breakdown = {
        "title": title_bd,
        "skills": skill_bd,
        "experience": exp_bd,
        "education": edu_bd,
        "behavioral": beh_bd,
        "location": loc_bd,
        "text": txt_breakdown,
        "adversarial_penalty": adv_penalty,
        "adversarial_flags": adv_flags,
        "component_scores": {
            "title_relevance": title_score,
            "skill_match": skill_score,
            "experience_quality": exp_score,
            "text_similarity": txt_score,
            "behavioral": beh_score,
            "education": edu_score,
        },
        "base_score": base_score,
        "final_score": final_score,
    }

    return CandidateScore(
        candidate_id=cid,
        final_score=final_score,
        title_score=title_score,
        skill_score=skill_score,
        experience_score=exp_score,
        text_score=txt_score,
        behavioral_score=beh_score,
        education_score=edu_score,
        location_score=loc_multiplier,
        adversarial_penalty=adv_penalty,
        adversarial_flags=adv_flags,
        breakdown=breakdown,
    )
