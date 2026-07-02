"""
Integration test for the full scoring pipeline using sample candidates.
"""
import pytest
import json
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.scorer import score_candidate, CandidateScore

SAMPLE_PATH = r'c:\Users\krish\Downloads\[PUB] India_runs_data_and_ai_challenge\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge\sample_candidates.json'


@pytest.fixture(scope="module")
def sample_candidates():
    with open(SAMPLE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class TestScorerIntegration:
    def test_all_samples_score_without_error(self, sample_candidates):
        """Every candidate should score without exceptions."""
        for c in sample_candidates[:20]:
            score = score_candidate(c)
            assert isinstance(score, CandidateScore)
            assert 0.0 <= score.final_score <= 1.0

    def test_scores_vary_across_candidates(self, sample_candidates):
        """Scores should differentiate candidates — not all identical."""
        scores = [score_candidate(c).final_score for c in sample_candidates[:50]]
        unique_scores = len(set(round(s, 3) for s in scores))
        assert unique_scores > 10, f"Expected >10 unique scores, got {unique_scores}"

    def test_ai_engineer_outscores_marketing_manager(self, sample_candidates):
        """ML Engineer should rank above Marketing Manager on average."""
        ai_scores = []
        non_ai_scores = []
        for c in sample_candidates:
            score = score_candidate(c).final_score
            title = c["profile"]["current_title"]
            if title in {"ML Engineer", "AI Engineer", "Data Scientist", "Senior Machine Learning Engineer"}:
                ai_scores.append(score)
            elif title in {"Marketing Manager", "Accountant", "HR Manager"}:
                non_ai_scores.append(score)

        if ai_scores and non_ai_scores:
            avg_ai = sum(ai_scores) / len(ai_scores)
            avg_non_ai = sum(non_ai_scores) / len(non_ai_scores)
            assert avg_ai > avg_non_ai, (
                f"AI engineers (avg={avg_ai:.3f}) should outscore non-AI (avg={avg_non_ai:.3f})"
            )
