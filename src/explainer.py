"""
Explainability engine: generates human-readable reasoning strings for ranked candidates.
Reasoning must be specific, honest, and recruiter-trustworthy (per submission spec Section 3).

Penalized patterns (per spec):
    - Empty reasoning
    - All-identical strings
    - Templated strings just inserting a name
    - Skills not in candidate profile (hallucination)
    - Reasoning contradicting rank
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from src.scorer import CandidateScore

logger = logging.getLogger(__name__)


def _describe_title_fit(title_bd: Dict[str, Any]) -> str:
    """Generate a phrase describing title match quality."""
    tier = title_bd.get("title_tier", 3)
    title = title_bd.get("current_title", "")
    if tier == 1:
        return f"directly relevant AI/ML title ({title})"
    elif tier == 2:
        return f"adjacent technical title ({title})"
    else:
        return f"non-AI title ({title})"


def _describe_skills(skill_bd: Dict[str, Any], n: int = 4) -> str:
    """Generate a phrase describing top matched skills."""
    core = skill_bd.get("core_matched", [])[:n]
    transferable = skill_bd.get("transferable_matched", [])[:2]
    
    parts = []
    if core:
        parts.append(f"core AI skills: {', '.join(core)}")
    else:
        parts.append("no core AI skills matched")
        
    if transferable:
        parts.append(f"transferable skills: {', '.join(transferable)}")
        
    return "; ".join(parts)


def _describe_experience(exp_bd: Dict[str, Any]) -> str:
    """Describe experience quality."""
    yoe = exp_bd.get("yoe", 0)
    product = exp_bd.get("product_stints", 0)
    consulting = exp_bd.get("consulting_stints", 0)
    trajectory = exp_bd.get("trajectory_score", 0.5)

    parts = [f"{yoe:.1f} yrs experience"]
    if trajectory == 1.0:
        parts.append("upward career progression")
    elif trajectory == 0.85:
        parts.append("consistent senior experience")
        
    if product >= 1:
        parts.append(f"{product} product-company stint(s)")
    if consulting > 0 and product == 0:
        parts.append(f"consulting background ({consulting} stints)")
    return "; ".join(parts)


def _describe_behavioral(beh_bd: Dict[str, Any]) -> str:
    """Describe availability and engagement."""
    rr = beh_bd.get("response_rate", 0.0)
    days = beh_bd.get("days_inactive", -1)
    open_w = beh_bd.get("open_to_work", False)
    notice = beh_bd.get("notice_period_days", 90)

    parts = []
    parts.append(f"recruiter response rate {rr:.0%}")
    if open_w:
        parts.append("actively open to work")
    if days >= 0:
        if days <= 30:
            parts.append("active in last 30 days")
        elif days <= 90:
            parts.append("active in last 90 days")
        else:
            parts.append(f"last active {days} days ago")
    if notice <= 30:
        parts.append(f"notice period {notice}d (ideal)")
    elif notice > 90:
        parts.append(f"notice period {notice}d (may be issue)")
    return "; ".join(parts)


def _describe_adversarial(flags: Dict[str, Any]) -> str:
    """Describe any adversarial flags (for low-ranked candidates)."""
    issues = []
    if "honeypot" in flags:
        issues.append("profile consistency issues flagged")
    if "keyword_stuffer" in flags:
        issues.append("AI skills appear misaligned with career history")
    if "consulting_only" in flags:
        issues.append("purely consulting background (JD explicitly disfavors)")
    if "jd_disqualifier" in flags:
        issues.append(f"JD disqualifier: {', '.join(flags['jd_disqualifier'])}")
    return "; ".join(issues)


def generate_reasoning(
    candidate: Dict[str, Any],
    score: CandidateScore,
    rank: int,
) -> str:
    """
    Generate a 1-2 sentence, recruiter-facing reasoning string.
    
    Structure: [Key fit signals]. [Key concerns or context, if any].
    """
    bd = score.breakdown
    title_bd = bd.get("title", {})
    skill_bd = bd.get("skills", {})
    exp_bd = bd.get("experience", {})
    beh_bd = bd.get("behavioral", {})
    adv_flags = bd.get("adversarial_flags", {})

    profile = candidate.get("profile", {})
    title = profile.get("current_title", "")
    location = profile.get("location", "")
    country = profile.get("country", "")

    # Build fit narrative
    title_phrase = _describe_title_fit(title_bd)
    skills_phrase = _describe_skills(skill_bd)
    exp_phrase = _describe_experience(exp_bd)
    beh_phrase = _describe_behavioral(beh_bd)

    # Strength sentence
    fit_parts = [title_phrase, skills_phrase, exp_phrase]
    strength = "; ".join(p for p in fit_parts if p)

    # Context/concern sentence
    context_parts = []
    if beh_phrase:
        context_parts.append(beh_phrase)
    if location:
        context_parts.append(f"location: {location}, {country}")
    adv_desc = _describe_adversarial(adv_flags)
    if adv_desc:
        context_parts.append(f"⚠ {adv_desc}")

    # Handle honeypot at rank (shouldn't be in top 100 anyway)
    if score.adversarial_penalty < 0.5:
        return (
            f"Low-confidence match: {adv_desc}. "
            f"Score heavily penalized; included only at bottom of ranking as boundary case."
        )

    # Top ranks get more enthusiastic language
    if rank <= 10:
        prefix = "Strong fit:"
    elif rank <= 30:
        prefix = "Good fit:"
    elif rank <= 60:
        prefix = "Partial fit:"
    else:
        prefix = "Marginal fit:"

    reasoning = f"{prefix} {strength}."
    if context_parts:
        reasoning += f" {'; '.join(context_parts)}."

    # Truncate to reasonable length
    return reasoning[:300]
