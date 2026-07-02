import os
import json
import tempfile
import pytest
from src.loader import stream_candidates, load_all_candidates, _validate

def test_validate_valid_record():
    record = {
        "candidate_id": "1",
        "profile": {k: "" for k in [
            "anonymized_name", "headline", "summary", "location", "country",
            "years_of_experience", "current_title", "current_company",
            "current_company_size", "current_industry"
        ]},
        "career_history": [],
        "education": [],
        "skills": [],
        "redrob_signals": {k: "" for k in [
            "profile_completeness_score", "signup_date", "last_active_date",
            "open_to_work_flag", "profile_views_received_30d", "applications_submitted_30d",
            "recruiter_response_rate", "avg_response_time_hours", "skill_assessment_scores",
            "connection_count", "endorsements_received", "notice_period_days",
            "expected_salary_range_inr_lpa", "preferred_work_mode", "willing_to_relocate",
            "github_activity_score", "search_appearance_30d", "saved_by_recruiters_30d",
            "interview_completion_rate", "offer_acceptance_rate",
            "verified_email", "verified_phone", "linkedin_connected"
        ]}
    }
    assert _validate(record, 0) == True

def test_validate_missing_top_field():
    record = {"candidate_id": "1"}
    assert _validate(record, 0) == False

def test_stream_candidates():
    record = {
        "candidate_id": "1",
        "profile": {k: "" for k in [
            "anonymized_name", "headline", "summary", "location", "country",
            "years_of_experience", "current_title", "current_company",
            "current_company_size", "current_industry"
        ]},
        "career_history": [],
        "education": [],
        "skills": [],
        "redrob_signals": {k: "" for k in [
            "profile_completeness_score", "signup_date", "last_active_date",
            "open_to_work_flag", "profile_views_received_30d", "applications_submitted_30d",
            "recruiter_response_rate", "avg_response_time_hours", "skill_assessment_scores",
            "connection_count", "endorsements_received", "notice_period_days",
            "expected_salary_range_inr_lpa", "preferred_work_mode", "willing_to_relocate",
            "github_activity_score", "search_appearance_30d", "saved_by_recruiters_30d",
            "interview_completion_rate", "offer_acceptance_rate",
            "verified_email", "verified_phone", "linkedin_connected"
        ]}
    }
    with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
        f.write(json.dumps(record) + "\n")
        f.write("{invalid json\n")
        path = f.name
        
    try:
        candidates = load_all_candidates(path)
        assert len(candidates) == 1
    finally:
        os.unlink(path)

def test_stream_candidates_file_not_found():
    with pytest.raises(FileNotFoundError):
        list(stream_candidates("non_existent_file.jsonl"))
