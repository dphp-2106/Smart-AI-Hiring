"""
Unit tests for the adversarial detection module.
"""
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.features.adversarial_features import (
    detect_honeypot,
    detect_keyword_stuffer,
    detect_consulting_only,
    compute_adversarial_penalty,
)
from src import config


def _make_candidate(
    title="ML Engineer",
    yoe=6.0,
    skills=None,
    career=None,
    career_months=None,
    notice=30,
):
    if career is None:
        months = career_months or int(yoe * 12)
        career = [{"company": "Globex Inc", "title": title, "start_date": "2020-01-01",
                   "end_date": None, "duration_months": months, "is_current": True,
                   "industry": "Software", "company_size": "51-200",
                   "description": "Built ML systems using Python, PyTorch, and transformers."}]
    if skills is None:
        skills = [{"name": "Python", "proficiency": "advanced", "endorsements": 20, "duration_months": 36}]

    return {
        "candidate_id": "CAND_TEST_001",
        "profile": {
            "anonymized_name": "Test Candidate",
            "headline": f"{title} | AI",
            "summary": "Summary here",
            "location": "Bangalore",
            "country": "India",
            "years_of_experience": yoe,
            "current_title": title,
            "current_company": career[0]["company"],
            "current_company_size": "51-200",
            "current_industry": "Software",
        },
        "career_history": career,
        "education": [],
        "skills": skills,
        "certifications": [],
        "languages": [],
        "redrob_signals": {
            "profile_completeness_score": 75.0,
            "signup_date": "2024-01-01",
            "last_active_date": "2026-06-01",
            "open_to_work_flag": True,
            "profile_views_received_30d": 10,
            "applications_submitted_30d": 2,
            "recruiter_response_rate": 0.6,
            "avg_response_time_hours": 12.0,
            "skill_assessment_scores": {},
            "connection_count": 200,
            "endorsements_received": 15,
            "notice_period_days": notice,
            "expected_salary_range_inr_lpa": {"min": 20.0, "max": 35.0},
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": True,
            "github_activity_score": 65.0,
            "search_appearance_30d": 50,
            "saved_by_recruiters_30d": 3,
            "interview_completion_rate": 0.85,
            "offer_acceptance_rate": 0.9,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
        },
    }


class TestHoneypotDetection:
    def test_clean_profile_not_flagged(self):
        c = _make_candidate(yoe=6.0, career_months=72)
        is_hp, evidence = detect_honeypot(c)
        assert not is_hp, f"Clean profile flagged: {evidence}"

    def test_career_months_exceeds_yoe(self):
        # Career history totals 25 years but YoE says 9
        c = _make_candidate(yoe=9.0, career_months=300)  # 25 years career
        is_hp, evidence = detect_honeypot(c)
        assert is_hp, "Should flag career_months >> yoe"
        assert any("exceeds" in e for e in evidence)

    def test_expert_zero_months(self):
        skills = [
            {"name": "Python", "proficiency": "expert", "endorsements": 0, "duration_months": 0},
            {"name": "PyTorch", "proficiency": "expert", "endorsements": 0, "duration_months": 0},
            {"name": "NLP", "proficiency": "expert", "endorsements": 0, "duration_months": 0},
            {"name": "FAISS", "proficiency": "expert", "endorsements": 0, "duration_months": 0},
            {"name": "MLflow", "proficiency": "expert", "endorsements": 0, "duration_months": 0},
            {"name": "Kubernetes", "proficiency": "expert", "endorsements": 0, "duration_months": 0},
        ]
        c = _make_candidate(yoe=6.0, career_months=70, skills=skills)
        is_hp, evidence = detect_honeypot(c)
        assert is_hp, "Should flag expert+0months"

    def test_too_many_experts(self):
        # 12+ truly unsupported expert skills + career mismatch → honeypot
        skills = [
            {"name": f"Skill{i}", "proficiency": "expert", "endorsements": 0, "duration_months": 0}
            for i in range(12)
        ]
        c = _make_candidate(yoe=5.0, career_months=120, skills=skills)
        is_hp, evidence = detect_honeypot(c)
        assert is_hp, f"12 unsupported expert skills + career mismatch should be honeypot. Evidence: {evidence}"

    def test_mass_zero_endorsements(self):
        skills = [
            {"name": f"Skill{i}", "proficiency": "intermediate", "endorsements": 0, "duration_months": 12}
            for i in range(15)
        ]
        c = _make_candidate(yoe=6.0, career_months=70, skills=skills)
        # This alone might not trigger (need 2 signals), but combining with yoe mismatch should
        # Let's add career months discrepancy too
        c['career_history'][0]['duration_months'] = 200  # impossible
        is_hp, evidence = detect_honeypot(c)
        # At minimum, we should have the mass zero endorsements + career mismatch
        assert len(evidence) >= 1


class TestKeywordStuffer:
    def test_ai_engineer_with_ai_skills_clean(self):
        ai_skills = [
            {"name": s, "proficiency": "advanced", "endorsements": 10, "duration_months": 24}
            for s in ["Python", "PyTorch", "NLP", "FAISS", "XGBoost", "Deep Learning", "MLOps"]
        ]
        c = _make_candidate(title="ML Engineer", skills=ai_skills)
        is_stuffer, _ = detect_keyword_stuffer(c)
        assert not is_stuffer, "AI Engineer with AI skills should not be flagged"

    def test_marketing_manager_with_many_ai_skills(self):
        ai_skills = [
            {"name": s, "proficiency": "intermediate", "endorsements": 1, "duration_months": 6}
            for s in ["Python", "PyTorch", "NLP", "FAISS", "XGBoost", "Deep Learning",
                      "Machine Learning", "MLOps", "Transformers", "BERT"]
        ]
        career = [{
            "company": "Acme Corp", "title": "Marketing Manager",
            "start_date": "2020-01-01", "end_date": None,
            "duration_months": 72, "is_current": True,
            "industry": "Marketing", "company_size": "201-500",
            "description": "Managed social media campaigns and email marketing. Led content strategy."
        }]
        c = _make_candidate(title="Marketing Manager", skills=ai_skills, career=career)
        is_stuffer, evidence = detect_keyword_stuffer(c)
        assert is_stuffer, f"Marketing Manager with bulk AI skills should be flagged. Evidence: {evidence}"


class TestConsultingOnly:
    def test_pure_consulting_flagged(self):
        career = [
            {"company": "TCS", "title": "ML Engineer", "start_date": "2020-01-01",
             "end_date": None, "duration_months": 48, "is_current": True,
             "industry": "IT Services", "company_size": "10001+", "description": ""},
            {"company": "Infosys", "title": "Data Scientist", "start_date": "2018-01-01",
             "end_date": "2020-01-01", "duration_months": 24, "is_current": False,
             "industry": "IT Services", "company_size": "10001+", "description": ""},
        ]
        c = _make_candidate(career=career)
        is_consulting, penalty = detect_consulting_only(c)
        assert is_consulting
        assert penalty < 1.0

    def test_product_company_not_flagged(self):
        career = [
            {"company": "Globex Inc", "title": "ML Engineer", "start_date": "2022-01-01",
             "end_date": None, "duration_months": 24, "is_current": True,
             "industry": "Software", "company_size": "51-200", "description": ""},
            {"company": "TCS", "title": "Data Engineer", "start_date": "2019-01-01",
             "end_date": "2022-01-01", "duration_months": 36, "is_current": False,
             "industry": "IT Services", "company_size": "10001+", "description": ""},
        ]
        c = _make_candidate(career=career)
        is_consulting, penalty = detect_consulting_only(c)
        assert not is_consulting, "Mixed product+consulting should not be flagged"


class TestJDDisqualifiers:
    def test_long_notice_period_disqualified(self):
        c = _make_candidate(notice=120)
        from src.features.adversarial_features import detect_jd_disqualifiers
        is_disqualified, penalty, evidence = detect_jd_disqualifiers(c)
        assert is_disqualified is True
        assert penalty == 0.20
        assert "notice period" in evidence[0]

    def test_zero_yoe_disqualified(self):
        c = _make_candidate(yoe=0.5)
        from src.features.adversarial_features import detect_jd_disqualifiers
        is_disqualified, penalty, evidence = detect_jd_disqualifiers(c)
        assert is_disqualified is True
        assert penalty == 0.10
        assert "yoe" in evidence[0]

    def test_valid_candidate_not_disqualified(self):
        c = _make_candidate(notice=30, yoe=7.0)
        from src.features.adversarial_features import detect_jd_disqualifiers
        is_disqualified, penalty, evidence = detect_jd_disqualifiers(c)
        assert is_disqualified is False
        assert penalty == 1.0


class TestAdversarialPenalty:
    def test_honeypot_gets_low_score(self):
        skills = [
            {"name": f"Skill{i}", "proficiency": "expert", "endorsements": 0, "duration_months": 0}
            for i in range(8)
        ]
        c = _make_candidate(yoe=5.0, career_months=200, skills=skills)
        penalty, flags = compute_adversarial_penalty(c)
        assert penalty < 0.5, f"Honeypot penalty should be < 0.5, got {penalty}"
        assert "honeypot" in flags

    def test_clean_candidate_no_penalty(self):
        c = _make_candidate(yoe=6.0, career_months=72)
        penalty, flags = compute_adversarial_penalty(c)
        assert penalty == 1.0, f"Clean candidate should have no penalty, got {penalty}"
        assert not flags
