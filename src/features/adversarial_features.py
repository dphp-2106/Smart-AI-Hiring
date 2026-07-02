"""
Adversarial detection: honeypots, keyword stuffers, and impossible profiles.
Each detector returns a penalty multiplier (1.0 = no penalty, 0.0 = full discard).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

from src import config
from src.utils import clamp

logger = logging.getLogger(__name__)


def detect_honeypot(candidate: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Identify profiles with internally inconsistent or implausible claims.

    Returns:
        (is_honeypot: bool, evidence: List[str])

    Honeypot signals (per submission_spec.docx Section 7):
        - career_months >> declared years_of_experience
        - 'expert' proficiency with 0 months duration
        - Unrealistic number of 'expert'-level skills (≥6)
        - All skills have 0 endorsements (mass keyword injection)
    """
    evidence: List[str] = []

    profile = candidate.get("profile", {})
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])

    yoe: float = profile.get("years_of_experience", 0.0)
    total_career_months: int = sum(r.get("duration_months", 0) for r in career)
    career_years: float = total_career_months / 12.0

    # 1. career timeline >> declared YoE
    if career_years > yoe + config.HONEYPOT_CAREER_MONTHS_EXCESS:
        evidence.append(
            f"career_years={career_years:.1f} exceeds yoe={yoe} by "
            f"{career_years - yoe:.1f}yr (threshold: {config.HONEYPOT_CAREER_MONTHS_EXCESS}yr)"
        )

    # 2. Expert skill with 0 months — physically impossible claim
    if config.HONEYPOT_EXPERT_ZERO_MONTHS:
        for s in skills:
            if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0:
                evidence.append(f"expert proficiency with 0 months: '{s.get('name', '?')}'")

    # 3. Suspiciously many 'expert' proficiencies
    # Only flag if experts lack duration backing OR there are absurdly many (>=10)
    expert_count = sum(1 for s in skills if s.get("proficiency") == "expert")
    unsupported_experts = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and s.get("duration_months", 1) < 12
    )
    # Flag only when 10+ total experts OR 6+ with many unsupported by duration
    if expert_count >= 10 and unsupported_experts >= 3:
        evidence.append(f"{expert_count} expert-level skills with {unsupported_experts} lacking duration backing")
    elif expert_count >= 12:  # Truly absurd claim regardless of duration
        evidence.append(f"{expert_count} expert-level skills (threshold: 12)")

    # 4. Mass 0-endorsement injection across many skills
    if len(skills) >= config.HONEYPOT_MASS_ZERO_ENDORSEMENTS_MIN:
        if all(s.get("endorsements", 0) == 0 for s in skills):
            evidence.append(f"{len(skills)} skills all with 0 endorsements (mass injection)")

    # career_months >> yoe alone is strong enough; expert+0months alone is also strong
    # Other single signals require 2+ to avoid false positives
    strong_single = (
        any("exceeds" in e for e in evidence) or
        any("expert proficiency with 0 months" in e for e in evidence)
    )
    is_honeypot = strong_single or len(evidence) >= 2  # require 1 strong OR 2+ weak signals
    return is_honeypot, evidence


def detect_keyword_stuffer(candidate: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Identify profiles that inject AI keywords not supported by actual career history.

    A keyword stuffer has:
        - A clearly non-AI title (e.g. Marketing Manager, Accountant)
        - ≥N AI-relevant skills listed
        - No meaningful AI experience in career_history descriptions
    """
    evidence: List[str] = []

    profile = candidate.get("profile", {})
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])

    title = profile.get("current_title", "")
    is_non_ai_title = title in config.NON_AI_TITLES

    # Count AI skills listed
    skill_names = {s.get("name", "") for s in skills}
    ai_skill_count = len(skill_names & config.CORE_AI_SKILLS)

    if is_non_ai_title and ai_skill_count >= config.KEYWORD_STUFFER_NON_AI_TITLE_AI_SKILLS:
        # Verify whether career descriptions actually back up AI claims
        all_descriptions = " ".join(r.get("description", "") for r in career).lower()
        ai_terms_in_descriptions = sum(
            1 for term in ["machine learning", "deep learning", "neural", "model", "nlp",
                           "embedding", "transformers", "pytorch", "tensorflow", "training"]
            if term in all_descriptions
        )
        if ai_terms_in_descriptions < 2:
            evidence.append(
                f"Non-AI title '{title}' with {ai_skill_count} AI skills "
                f"but only {ai_terms_in_descriptions} AI terms in career descriptions"
            )

    is_stuffer = len(evidence) >= 1
    return is_stuffer, evidence


def detect_consulting_only(candidate: Dict[str, Any]) -> Tuple[bool, float]:
    """
    Check if ALL career experience is at pure consulting firms with no product-company stint.

    Returns:
        (is_consulting_only: bool, penalty_multiplier: float)
    """
    career = candidate.get("career_history", [])
    if not career:
        return False, 1.0

    companies = [r.get("company", "").strip() for r in career]
    consulting_count = sum(1 for c in companies if c in config.CONSULTING_FIRMS)
    product_count = sum(1 for c in companies if c in config.PRODUCT_COMPANIES)

    # Pure consulting = all companies are consulting firms, no product company
    if consulting_count == len(companies) and product_count == 0:
        return True, config.PENALTY_CONSULTING_ONLY

    # Majority consulting with no product = partial penalty
    if len(companies) > 0 and consulting_count / len(companies) >= 0.8 and product_count == 0:
        return True, config.PENALTY_CONSULTING_ONLY

    return False, 1.0


def detect_jd_disqualifiers(candidate: Dict[str, Any]) -> Tuple[bool, float, List[str]]:
    """
    Check for absolute JD disqualifiers (R2).
    - Notice period > 90 days
    - 0 Years of Experience for a Senior role
    Returns: (is_disqualified, penalty_multiplier, evidence)
    """
    evidence: List[str] = []
    penalty = 1.0
    
    signals = candidate.get("redrob_signals", {})
    profile = candidate.get("profile", {})
    
    notice_period = signals.get("notice_period_days", 90)
    yoe = profile.get("years_of_experience", 0.0)
    
    if notice_period > 90:
        penalty *= config.PENALTY_LONG_NOTICE
        evidence.append(f"notice period {notice_period}d > 90d (JD hard limit)")
        
    if yoe < 1.0:
        penalty *= config.PENALTY_ZERO_YOE
        evidence.append(f"yoe={yoe} too low for Senior role (JD hard limit)")
        
    is_disqualified = len(evidence) > 0
    return is_disqualified, clamp(penalty, 0.0, 1.0), evidence


def compute_adversarial_penalty(candidate: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """
    Run all adversarial detectors and compute a combined penalty multiplier.

    Returns:
        (penalty_multiplier: float, flags: dict with detection details)
    """
    penalty = 1.0
    flags: Dict[str, Any] = {}

    # Honeypot check
    is_honeypot, hp_evidence = detect_honeypot(candidate)
    if is_honeypot:
        penalty *= config.PENALTY_HONEYPOT
        flags["honeypot"] = hp_evidence
        logger.debug("Honeypot: %s → %s", candidate.get("candidate_id"), hp_evidence)

    # Keyword stuffer check
    is_stuffer, ks_evidence = detect_keyword_stuffer(candidate)
    if is_stuffer:
        penalty *= config.PENALTY_KEYWORD_STUFFER
        flags["keyword_stuffer"] = ks_evidence
        logger.debug("Keyword stuffer: %s", candidate.get("candidate_id"))

    # Consulting-only check
    is_consulting, consulting_penalty = detect_consulting_only(candidate)
    if is_consulting:
        penalty *= consulting_penalty
        flags["consulting_only"] = True
        
    # JD Disqualifiers (R2)
    is_disqualified, disqualifier_penalty, disqualifier_evidence = detect_jd_disqualifiers(candidate)
    if is_disqualified:
        penalty *= disqualifier_penalty
        flags["jd_disqualifier"] = disqualifier_evidence
        logger.debug("JD Disqualifier: %s → %s", candidate.get("candidate_id"), disqualifier_evidence)

    return clamp(penalty, 0.0, 1.0), flags
