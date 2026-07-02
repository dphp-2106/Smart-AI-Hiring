"""
Experience quality features.
Evaluates years of experience, title relevance, career trajectory,
and product-company vs. consulting exposure.
"""
from __future__ import annotations

import logging
import math
from datetime import date
from typing import Any, Dict, List, Tuple

from src import config
from src.utils import clamp, parse_date

logger = logging.getLogger(__name__)


def _title_tier(title: str) -> int:
    """
    Return the relevance tier of a job title.
    Tier 1 = direct AI/ML match (best)
    Tier 2 = adjacent software engineering
    Tier 3 = non-AI (penalized)
    """
    if title in config.AI_ENGINEER_TITLES:
        return 1
    if title in config.ADJACENT_TITLES:
        return 2
    if title in config.NON_AI_TITLES:
        return 3
    return 2  # default: unknown titles treated as adjacent


def compute_title_relevance_score(candidate: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """
    Score based on current and past job titles.
    The current title is the primary signal; past titles contribute as well.

    Scoring:
        - Tier 1 title: 1.0 (current), 0.5 (past)
        - Tier 2 title: 0.5 (current), 0.25 (past)
        - Tier 3 title: 0.0 (current penalized), 0.0 (past)
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])

    current_title = profile.get("current_title", "")
    tier = _title_tier(current_title)

    if tier == 1:
        current_score = 1.0
    elif tier == 2:
        current_score = 0.50
    else:  # tier 3 — non-AI
        current_score = 0.05

    # Past title bonus: any tier-1 past title adds up to 0.2
    past_tier1_count = 0
    past_tier2_count = 0
    for role in career:
        past_title = role.get("title", "")
        if past_title == current_title:
            continue
        past_tier = _title_tier(past_title)
        if past_tier == 1:
            past_tier1_count += 1
        elif past_tier == 2:
            past_tier2_count += 1

    past_bonus = clamp(past_tier1_count * 0.10 + past_tier2_count * 0.03, 0.0, 0.20)
    score = clamp(current_score + past_bonus)

    return score, {
        "current_title": current_title,
        "title_tier": tier,
        "current_score": current_score,
        "past_tier1_roles": past_tier1_count,
        "past_tier2_roles": past_tier2_count,
        "past_bonus": past_bonus,
        "title_score": score,
    }


def compute_experience_quality_score(candidate: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """
    Score experience quality: YoE fit, product-company exposure, career progression.

    Sub-components:
    1. YoE fit (0.40 weight): How well YoE aligns with the JD's 5–9 year sweet spot
    2. Product-company exposure (0.30 weight): Did they work at product companies?
    3. Career consistency (0.15 weight): Stable progression, no job-hopping red flags
    4. Trajectory (0.15 weight): Upward progression (e.g. Junior -> Senior -> Lead)
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])

    yoe = profile.get("years_of_experience", 0.0)

    # 1. YoE fit — bell-curve centered on [6, 8], with gradual falloff
    yoe_ideal_center = (config.JD_YOE_IDEAL_MIN + config.JD_YOE_IDEAL_MAX) / 2  # 7.0
    if config.JD_YOE_IDEAL_MIN <= yoe <= config.JD_YOE_IDEAL_MAX:
        yoe_score = 1.0
    elif config.JD_YOE_MIN <= yoe < config.JD_YOE_IDEAL_MIN:
        # Linear ramp from 0.6 at 5yrs to 1.0 at 6yrs
        yoe_score = 0.60 + 0.40 * (yoe - config.JD_YOE_MIN) / (config.JD_YOE_IDEAL_MIN - config.JD_YOE_MIN)
    elif config.JD_YOE_IDEAL_MAX < yoe <= config.JD_YOE_MAX:
        # Linear decay from 1.0 at 8yrs to 0.7 at 9yrs
        yoe_score = 1.0 - 0.30 * (yoe - config.JD_YOE_IDEAL_MAX) / (config.JD_YOE_MAX - config.JD_YOE_IDEAL_MAX)
    elif yoe < config.JD_YOE_MIN:
        # Under-experienced: linear from 0.2 at 1yr to 0.6 at 5yr
        yoe_score = 0.20 + 0.40 * (yoe - 1.0) / max(config.JD_YOE_MIN - 1.0, 1)
    else:
        # Over-experienced (>9yr): moderate, not disqualifying
        yoe_score = clamp(0.70 - 0.02 * (yoe - config.JD_YOE_MAX), 0.40, 0.70)

    # 2. Product-company exposure
    companies = [r.get("company", "") for r in career]
    product_stints = sum(1 for c in companies if c in config.PRODUCT_COMPANIES)
    consulting_stints = sum(1 for c in companies if c in config.CONSULTING_FIRMS)

    if product_stints >= 2:
        product_score = 1.0
    elif product_stints == 1:
        product_score = 0.70
    elif consulting_stints == len(companies) and len(companies) > 0:
        product_score = 0.15  # Pure consulting — JD explicitly disfavors
    else:
        product_score = 0.40  # Unknown companies — neutral

    # 3. Career consistency — average tenure per role (prefer 18+ months)
    if career:
        tenures = [r.get("duration_months", 0) for r in career]
        avg_tenure = sum(tenures) / len(tenures)
        # Reward average tenure ≥ 18 months; penalize job-hopping (<12 months avg)
        if avg_tenure >= 24:
            consistency_score = 1.0
        elif avg_tenure >= 18:
            consistency_score = 0.85
        elif avg_tenure >= 12:
            consistency_score = 0.70
        else:
            consistency_score = 0.40
    else:
        consistency_score = 0.50

    # 4. Career trajectory — upward progression
    # Assign levels based on keywords
    def get_level(t: str) -> int:
        t = t.lower()
        if any(x in t for x in ["vp", "director", "head", "manager"]): return 6
        if any(x in t for x in ["staff", "principal", "lead", "architect"]): return 5
        if "senior" in t or "sr" in t: return 4
        if any(x in t for x in ["junior", "jr", "associate", "intern", "trainee"]): return 2
        return 3 # mid/regular

    trajectory_score = 0.50 # Neutral default
    if career and len(career) > 1:
        # Assuming career is newest to oldest or just finding max/min
        levels = [get_level(r.get("title", "")) for r in career]
        if max(levels) > min(levels):
            # Demonstrated promotion / upward mobility
            trajectory_score = 1.0
        elif max(levels) == min(levels) and max(levels) >= 4:
            # Consistently senior
            trajectory_score = 0.85
        else:
            # Lateral moves at mid/junior level
            trajectory_score = 0.60

    # Weighted combination
    final_score = clamp(0.40 * yoe_score + 0.30 * product_score + 0.15 * consistency_score + 0.15 * trajectory_score)

    return final_score, {
        "yoe": yoe,
        "yoe_score": yoe_score,
        "product_stints": product_stints,
        "consulting_stints": consulting_stints,
        "product_score": product_score,
        "avg_tenure_months": sum(r.get("duration_months", 0) for r in career) / max(len(career), 1),
        "consistency_score": consistency_score,
        "trajectory_score": trajectory_score,
        "experience_score": final_score,
    }
