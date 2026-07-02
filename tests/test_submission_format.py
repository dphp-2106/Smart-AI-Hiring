"""
Tests for submission format validation (mirrors the competition's validate_submission.py).
"""
import csv
import pytest
import sys, os
import tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from validate_submission import validate_submission


def _write_submission(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for row in rows:
            writer.writerow(row)


def _make_valid_rows(n=100):
    """Generate n valid rows, scores non-increasing."""
    rows = []
    for i in range(n):
        cid = f"CAND_{i+1:07d}"
        rank = i + 1
        score = round(1.0 - i * 0.008, 4)
        reasoning = f"Candidate {i+1} explanation: strong AI background."
        rows.append([cid, rank, score, reasoning])
    return rows


class TestSubmissionFormat:
    def test_valid_submission_passes(self):
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as tmp:
            path = tmp.name

        rows = _make_valid_rows(100)
        _write_submission(rows, path)
        errors = validate_submission(path)
        assert errors == [], f"Valid submission had errors: {errors}"
        os.unlink(path)

    def test_wrong_row_count_fails(self):
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as tmp:
            path = tmp.name

        rows = _make_valid_rows(99)  # Missing one row
        _write_submission(rows, path)
        errors = validate_submission(path)
        assert any("100" in e for e in errors), f"Should fail on 99 rows: {errors}"
        os.unlink(path)

    def test_duplicate_candidate_ids_fail(self):
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as tmp:
            path = tmp.name

        rows = _make_valid_rows(100)
        rows[1][0] = rows[0][0]  # Duplicate candidate_id
        _write_submission(rows, path)
        errors = validate_submission(path)
        assert any("duplicate" in e.lower() for e in errors)
        os.unlink(path)

    def test_score_must_be_non_increasing(self):
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as tmp:
            path = tmp.name

        rows = _make_valid_rows(100)
        # Swap scores to create increasing score
        rows[0][2], rows[1][2] = rows[1][2], rows[0][2]
        _write_submission(rows, path)
        errors = validate_submission(path)
        assert any("non-increasing" in e.lower() for e in errors)
        os.unlink(path)

    def test_invalid_candidate_id_format(self):
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as tmp:
            path = tmp.name

        rows = _make_valid_rows(100)
        rows[0][0] = "CANDIDATE_001"  # Wrong format
        _write_submission(rows, path)
        errors = validate_submission(path)
        assert any("CAND_XXXXXXX" in e for e in errors)
        os.unlink(path)

    def test_ranks_must_be_1_to_100(self):
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as tmp:
            path = tmp.name

        rows = _make_valid_rows(100)
        rows[0][1] = 101  # Rank out of range
        _write_submission(rows, path)
        errors = validate_submission(path)
        assert errors, "Rank 101 should cause validation failure"
        os.unlink(path)
