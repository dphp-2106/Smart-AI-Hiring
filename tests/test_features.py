"""
Unit tests for feature scoring modules.
"""
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.features.skill_features import compute_skill_score
from src.features.experience_features import (
    compute_title_relevance_score,
    compute_experience_quality_score,
)
from src.features.education_features import compute_education_score
from src.features.behavioral_features import compute_behavioral_score


def _make_candidate(**kwargs):
    """Build a minimal candidate dict for testing."""
    base = {
        "candidate_id": "CAND_TEST",
        "profile": {
            "anonymized_name": "Test",
            "headline": "ML Engineer",
            "summary": "Built ML systems",
            "location": kwargs.get("location", "Pune"),
            "country": kwargs.get("country", "India"),
            "years_of_experience": kwargs.get("yoe", 7.0),
            "current_title": kwargs.get("title", "ML Engineer"),
            "current_company": kwargs.get("company", "Globex Inc"),
            "current_company_size": "201-500",
            "current_industry": "Software",
        },
        "career_history": kwargs.get("career", [
            {
                "company": kwargs.get("company", "Globex Inc"),
                "title": kwargs.get("title", "ML Engineer"),
                "start_date": "2020-01-01",
                "end_date": None,
                "duration_months": 72,
                "is_current": True,
                "industry": "Software",
                "company_size": "201-500",
                "description": "Built ML systems using Python, PyTorch, and embedding-based retrieval.",
            }
        ]),
        "education": kwargs.get("education", [
            {
                "institution": "IIT Bombay",
                "degree": "B.Tech",
                "field_of_study": "Computer Science",
                "start_year": 2014,
                "end_year": 2018,
                "tier": "tier_1",
            }
        ]),
        "skills": kwargs.get("skills", [
            {"name": "Python", "proficiency": "advanced", "endorsements": 30, "duration_months": 60},
            {"name": "PyTorch", "proficiency": "advanced", "endorsements": 20, "duration_months": 48},
            {"name": "NLP", "proficiency": "advanced", "endorsements": 25, "duration_months": 36},
            {"name": "FAISS", "proficiency": "intermediate", "endorsements": 10, "duration_months": 24},
        ]),
        "certifications": [],
        "languages": [],
        "redrob_signals": {
            "profile_completeness_score": 85.0,
            "signup_date": "2024-01-01",
            "last_active_date": kwargs.get("last_active", "2026-06-20"),
            "open_to_work_flag": kwargs.get("open_to_work", True),
            "profile_views_received_30d": 20,
            "applications_submitted_30d": 3,
            "recruiter_response_rate": kwargs.get("response_rate", 0.7),
            "avg_response_time_hours": 8.0,
            "skill_assessment_scores": {},
            "connection_count": 300,
            "endorsements_received": 20,
            "notice_period_days": kwargs.get("notice", 30),
            "expected_salary_range_inr_lpa": {"min": 25.0, "max": 40.0},
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": kwargs.get("relocate", True),
            "github_activity_score": 70.0,
            "search_appearance_30d": 80,
            "saved_by_recruiters_30d": 5,
            "interview_completion_rate": 0.9,
            "offer_acceptance_rate": 0.8,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
        },
    }
    return base


class TestSkillFeatures:
    def test_strong_ai_candidate_scores_high(self):
        skills = [
            {"name": "Python", "proficiency": "advanced", "endorsements": 50, "duration_months": 60},
            {"name": "PyTorch", "proficiency": "advanced", "endorsements": 30, "duration_months": 48},
            {"name": "NLP", "proficiency": "advanced", "endorsements": 25, "duration_months": 36},
            {"name": "FAISS", "proficiency": "advanced", "endorsements": 15, "duration_months": 24},
            {"name": "Deep Learning", "proficiency": "advanced", "endorsements": 20, "duration_months": 40},
            {"name": "Machine Learning", "proficiency": "expert", "endorsements": 40, "duration_months": 60},
        ]
        c = _make_candidate(skills=skills)
        score, _ = compute_skill_score(c)
        assert score > 0.35, f"Strong AI candidate should score >0.35, got {score}"

    def test_no_ai_skills_scores_low(self):
        skills = [
            {"name": "Marketing", "proficiency": "intermediate", "endorsements": 10, "duration_months": 24},
            {"name": "SEO", "proficiency": "beginner", "endorsements": 5, "duration_months": 12},
        ]
        c = _make_candidate(skills=skills)
        score, _ = compute_skill_score(c)
        assert score < 0.15, f"Non-AI candidate should score <0.15, got {score}"

    def test_score_is_normalized(self):
        skills = [
            {"name": "Python", "proficiency": "advanced", "endorsements": 50, "duration_months": 60}
        ]
        c = _make_candidate(skills=skills)
        score, _ = compute_skill_score(c)
        assert 0.0 <= score <= 1.0

    def test_expert_with_endorsements_beats_beginner(self):
        advanced_skills = [
            {"name": "Python", "proficiency": "advanced", "endorsements": 30, "duration_months": 36}
        ]
        beginner_skills = [
            {"name": "Python", "proficiency": "beginner", "endorsements": 1, "duration_months": 3}
        ]
        c_adv = _make_candidate(skills=advanced_skills)
        c_beg = _make_candidate(skills=beginner_skills)
        score_adv, _ = compute_skill_score(c_adv)
        score_beg, _ = compute_skill_score(c_beg)
        assert score_adv > score_beg


class TestExperienceFeatures:
    def test_ai_engineer_title_scores_high(self):
        c = _make_candidate(title="ML Engineer")
        score, bd = compute_title_relevance_score(c)
        assert score >= 0.8, f"ML Engineer title should score >= 0.8, got {score}"
        assert bd["title_tier"] == 1

    def test_non_ai_title_scores_low(self):
        c = _make_candidate(title="Marketing Manager")
        score, bd = compute_title_relevance_score(c)
        assert score < 0.2, f"Marketing Manager should score <0.2, got {score}"
        assert bd["title_tier"] == 3

    def test_ideal_yoe_scores_high(self):
        c = _make_candidate(yoe=7.0)  # Sweet spot
        score, bd = compute_experience_quality_score(c)
        assert bd["yoe_score"] == 1.0

    def test_low_yoe_scores_lower(self):
        c = _make_candidate(yoe=2.0)
        score, bd = compute_experience_quality_score(c)
        assert bd["yoe_score"] < 0.5, f"2yr candidate should have low yoe_score, got {bd['yoe_score']}"


class TestEducationFeatures:
    def test_tier1_cs_scores_high(self):
        edu = [{"institution": "IIT Bombay", "degree": "B.Tech",
                "field_of_study": "Computer Science", "start_year": 2014, "end_year": 2018, "tier": "tier_1"}]
        c = _make_candidate(education=edu)
        score, _ = compute_education_score(c)
        assert score >= 0.75, f"IIT CS should score >= 0.75, got {score}"

    def test_tier4_non_relevant_scores_low(self):
        edu = [{"institution": "Unknown College", "degree": "B.A.",
                "field_of_study": "History", "start_year": 2010, "end_year": 2014, "tier": "tier_4"}]
        c = _make_candidate(education=edu)
        score, _ = compute_education_score(c)
        assert score < 0.5, f"Non-relevant low-tier should score <0.5, got {score}"


class TestBehavioralFeatures:
    def test_active_responsive_scores_high(self):
        c = _make_candidate(
            last_active="2026-07-01",
            open_to_work=True,
            response_rate=0.9,
            notice=15,
        )
        score, _ = compute_behavioral_score(c)
        assert score >= 0.6, f"Active responsive candidate should score >= 0.6, got {score}"

    def test_stale_inactive_scores_low(self):
        c = _make_candidate(
            last_active="2025-06-01",  # Over 1 year ago
            open_to_work=False,
            response_rate=0.05,
            notice=120,
        )
        score, _ = compute_behavioral_score(c)
        assert score < 0.45, f"Stale inactive candidate should score < 0.45, got {score}"


class TestLocationFeatures:
    def test_pune_noida_scores_highest(self):
        c1 = _make_candidate(location="Pune, Maharashtra")
        c2 = _make_candidate(location="Noida, UP")
        
        from src.features.location_features import compute_location_penalty
        m1, _ = compute_location_penalty(c1)
        m2, _ = compute_location_penalty(c2)
        assert m1 == 1.0, f"Pune should be tier 1 (1.0), got {m1}"
        assert m2 == 1.0, f"Noida should be tier 1 (1.0), got {m2}"

    def test_other_india_scores_mid(self):
        c = _make_candidate(location="Chennai", country="India")
        from src.features.location_features import compute_location_penalty
        m, _ = compute_location_penalty(c)
        assert m == 0.95, f"Other India should be tier 2 (0.95), got {m}"

    def test_abroad_scores_low(self):
        c1 = _make_candidate(location="San Francisco, CA", country="USA", relocate=False)
        c2 = _make_candidate(location="San Francisco, CA", country="USA", relocate=True)
        
        from src.features.location_features import compute_location_penalty
        m1, _ = compute_location_penalty(c1)
        m2, _ = compute_location_penalty(c2)
        assert m1 == 0.75, f"Abroad + no relocate should be 0.75, got {m1}"
        assert m2 == 0.80, f"Abroad + relocate should be 0.80, got {m2}"
