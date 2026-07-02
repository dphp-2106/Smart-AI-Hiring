"""
Behavioral signal features from Redrob platform engagement data.
Scores candidate availability and responsiveness — crucial for actual hireability.

JD explicitly states: "A perfect-on-paper candidate who hasn't logged in for 6 months
and has a 5% response rate is, for hiring purposes, not actually available."
"""
from __future__ import annotations

import logging
import math
from datetime import date
from typing import Any, Dict, Tuple

from src import config
from src.utils import clamp, days_since, parse_date

logger = logging.getLogger(__name__)

# Reference date for staleness computation (competition reference)
REFERENCE_DATE = date(2026, 7, 2)


def compute_behavioral_score(candidate: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """
    Compute behavioral engagement score [0, 1] from Redrob platform signals.

    Sub-components and weights:
        - Availability signals (0.35): open_to_work, recency of activity, notice period
        - Responsiveness (0.30): recruiter_response_rate, avg_response_time
        - Platform engagement (0.20): completeness, assessments, connections, views
        - Trust signals (0.15): verified_email/phone, linkedin, offer acceptance
    """
    signals = candidate.get("redrob_signals", {})

    # ── 1. Availability signals ──────────────────────────────────────────────
    open_to_work: bool = signals.get("open_to_work_flag", False)
    last_active_str: str = signals.get("last_active_date", "")
    last_active = parse_date(last_active_str)
    days_inactive = days_since(last_active, REFERENCE_DATE) if last_active else 9999
    notice_period: int = signals.get("notice_period_days", 90)

    # Activity recency score: active last 7d=1.0, 30d=0.85, 90d=0.60, 180d=0.30, 365d=0.10
    if days_inactive <= 7:
        recency_score = 1.00
    elif days_inactive <= 30:
        recency_score = 0.85
    elif days_inactive <= 90:
        recency_score = 0.60
    elif days_inactive <= 180:
        recency_score = 0.35
    elif days_inactive <= 365:
        recency_score = 0.15
    else:
        recency_score = 0.05

    # Notice period score: ≤30d → 1.0; ≤60d → 0.8; ≤90d → 0.6; >90d → 0.4
    if notice_period <= 30:
        notice_score = 1.00
    elif notice_period <= 60:
        notice_score = 0.80
    elif notice_period <= 90:
        notice_score = 0.60
    else:
        notice_score = clamp(0.60 - 0.01 * (notice_period - 90), 0.30, 0.60)

    open_to_work_score = 1.0 if open_to_work else 0.40

    availability_score = 0.4 * open_to_work_score + 0.35 * recency_score + 0.25 * notice_score

    # ── 2. Responsiveness ────────────────────────────────────────────────────
    response_rate: float = signals.get("recruiter_response_rate", 0.0)
    avg_response_hrs: float = signals.get("avg_response_time_hours", 999.0)

    # Response rate: directly maps to 0-1
    response_rate_score = clamp(response_rate)

    # Response time: ≤2h=1.0, ≤24h=0.8, ≤48h=0.6, ≤168h=0.4, >168h=0.2
    if avg_response_hrs <= 2:
        response_time_score = 1.00
    elif avg_response_hrs <= 24:
        response_time_score = 0.80
    elif avg_response_hrs <= 48:
        response_time_score = 0.60
    elif avg_response_hrs <= 168:
        response_time_score = 0.40
    else:
        response_time_score = 0.20

    responsiveness_score = 0.7 * response_rate_score + 0.3 * response_time_score

    # ── 3. Platform engagement ───────────────────────────────────────────────
    completeness: float = signals.get("profile_completeness_score", 0.0) / 100.0
    connections: int = signals.get("connection_count", 0)
    endorsements: int = signals.get("endorsements_received", 0)
    views_30d: int = signals.get("profile_views_received_30d", 0)
    search_30d: int = signals.get("search_appearance_30d", 0)
    saved_30d: int = signals.get("saved_by_recruiters_30d", 0)
    github_score: float = signals.get("github_activity_score", -1.0)
    interview_rate: float = signals.get("interview_completion_rate", 0.0)

    # Connection network score
    conn_score = clamp(math.log1p(connections) / math.log1p(500), 0, 1)

    # GitHub activity (if linked)
    if github_score >= 0:
        github_normalized = github_score / 100.0
    else:
        github_normalized = 0.30  # No GitHub — neutral, not penalized

    # Recruiter interest signals (views + saved)
    interest_score = clamp((views_30d / 50.0 + saved_30d / 10.0) / 2.0)

    engagement_score = (
        0.30 * completeness
        + 0.20 * interview_rate
        + 0.20 * github_normalized
        + 0.15 * conn_score
        + 0.15 * interest_score
    )

    # ── 4. Trust signals ─────────────────────────────────────────────────────
    verified_email: bool = signals.get("verified_email", False)
    verified_phone: bool = signals.get("verified_phone", False)
    linkedin: bool = signals.get("linkedin_connected", False)
    offer_accept: float = signals.get("offer_acceptance_rate", -1.0)

    trust_base = (
        (0.40 if verified_email else 0.0)
        + (0.30 if verified_phone else 0.0)
        + (0.20 if linkedin else 0.0)
    )
    # Offer acceptance: -1 means no history (neutral), >0 means reliable
    if offer_accept >= 0:
        trust_base += 0.10 * offer_accept
    else:
        trust_base += 0.05  # no history: small neutral bonus

    trust_score = clamp(trust_base)

    # ── Final behavioral score ────────────────────────────────────────────────
    behavioral_score = clamp(
        0.35 * availability_score
        + 0.30 * responsiveness_score
        + 0.20 * engagement_score
        + 0.15 * trust_score
    )

    # Apply stale+inactive penalty
    if days_inactive > config.STALE_INACTIVE_DAYS and not open_to_work:
        behavioral_score *= config.PENALTY_STALE_INACTIVE

    breakdown = {
        "days_inactive": days_inactive,
        "open_to_work": open_to_work,
        "notice_period_days": notice_period,
        "response_rate": response_rate,
        "availability_score": availability_score,
        "responsiveness_score": responsiveness_score,
        "engagement_score": engagement_score,
        "trust_score": trust_score,
        "behavioral_score": behavioral_score,
    }
    return clamp(behavioral_score), breakdown
