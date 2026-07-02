"""
Streaming JSONL loader for the candidate dataset.
Validates each record against the expected schema fields.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Generator, Dict, Any, List

logger = logging.getLogger(__name__)

REQUIRED_TOP_FIELDS = {"candidate_id", "profile", "career_history", "education", "skills", "redrob_signals"}
REQUIRED_PROFILE_FIELDS = {
    "anonymized_name", "headline", "summary", "location", "country",
    "years_of_experience", "current_title", "current_company",
    "current_company_size", "current_industry",
}
REQUIRED_SIGNAL_FIELDS = {
    "profile_completeness_score", "signup_date", "last_active_date",
    "open_to_work_flag", "profile_views_received_30d", "applications_submitted_30d",
    "recruiter_response_rate", "avg_response_time_hours", "skill_assessment_scores",
    "connection_count", "endorsements_received", "notice_period_days",
    "expected_salary_range_inr_lpa", "preferred_work_mode", "willing_to_relocate",
    "github_activity_score", "search_appearance_30d", "saved_by_recruiters_30d",
    "interview_completion_rate", "offer_acceptance_rate",
    "verified_email", "verified_phone", "linkedin_connected",
}


def _validate(record: Dict[str, Any], idx: int) -> bool:
    """Lightweight validation — logs a warning on schema mismatch but doesn't crash."""
    missing = REQUIRED_TOP_FIELDS - record.keys()
    if missing:
        logger.warning("Record %d (%s) missing fields: %s", idx, record.get("candidate_id", "?"), missing)
        return False
    profile_missing = REQUIRED_PROFILE_FIELDS - record["profile"].keys()
    if profile_missing:
        logger.warning("Record %d profile missing: %s", idx, profile_missing)
    signal_missing = REQUIRED_SIGNAL_FIELDS - record["redrob_signals"].keys()
    if signal_missing:
        logger.warning("Record %d signals missing: %s", idx, signal_missing)
    return True


def stream_candidates(path: str | Path) -> Generator[Dict[str, Any], None, None]:
    """
    Stream candidates one-at-a-time from a JSONL file to avoid loading
    the entire 487 MB dataset into memory at once.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Candidate file not found: {path}")

    invalid = 0
    total = 0
    with path.open("r", encoding="utf-8") as fh:
        for idx, raw_line in enumerate(fh):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                logger.error("JSON decode error at line %d: %s", idx + 1, exc)
                invalid += 1
                continue
            if _validate(record, idx):
                total += 1
                yield record
            else:
                invalid += 1

    logger.info("Streamed %d valid records; %d invalid skipped", total, invalid)


def load_all_candidates(path: str | Path) -> List[Dict[str, Any]]:
    """
    Load all candidates into memory (requires ~2 GB RAM for 100K records).
    Prefer stream_candidates() for memory-constrained environments.
    """
    return list(stream_candidates(path))
