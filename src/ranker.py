"""
Main pipeline orchestrator.
Coordinates loading, embedding, scoring, ranking, and output generation.

Design for ≤5 min runtime on CPU with 16 GB RAM:
    1. Load all 100K records into memory (~2 GB)
    2. Compute text embeddings in batch (100K × 384-dim ~= 150 MB float32)
    3. Score all candidates with vectorized operations
    4. Sort and select top-100
    5. Generate reasoning strings
"""
from __future__ import annotations

import csv
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src import config
from src.loader import load_all_candidates
from src.scorer import CandidateScore, score_candidate
from src.explainer import generate_reasoning
from src.features.text_features import (
    compute_text_embeddings_batch,
    get_jd_embedding,
    compute_text_score_from_embedding,
)
from src.utils import setup_logging, clamp

logger = logging.getLogger(__name__)


def run_pipeline(
    candidates_path: str | Path,
    output_path: str | Path,
    use_embeddings: bool = True,
) -> None:
    """
    End-to-end ranking pipeline.

    Args:
        candidates_path: Path to candidates.jsonl
        output_path: Path to write submission CSV
        use_embeddings: Whether to use sentence-transformer embeddings.
                        Set False for faster but less accurate scoring.
    """
    t0 = time.perf_counter()
    setup_logging()
    logger.info("═" * 60)
    logger.info("Redrob Intelligent Candidate Ranking Pipeline")
    logger.info("═" * 60)

    # ── Phase 1: Load candidates ─────────────────────────────────────────────
    logger.info("[Phase 1] Loading candidates from %s", candidates_path)
    t1 = time.perf_counter()
    candidates: List[Dict[str, Any]] = load_all_candidates(candidates_path)
    logger.info("  Loaded %d candidates in %.1fs", len(candidates), time.perf_counter() - t1)

    # ── Phase 2: Compute embeddings ──────────────────────────────────────────
    embedding_map: Dict[str, np.ndarray] = {}
    jd_embedding: Optional[np.ndarray] = None

    if use_embeddings:
        logger.info("[Phase 2] Computing text embeddings (batch_size=%d)", config.EMBEDDING_BATCH_SIZE)
        t2 = time.perf_counter()
        jd_embedding = get_jd_embedding()
        if jd_embedding is not None:
            embedding_map = compute_text_embeddings_batch(candidates)
            logger.info("  Embeddings computed in %.1fs", time.perf_counter() - t2)
        else:
            logger.warning("  Embedding model unavailable; text similarity will be skipped")
    else:
        logger.info("[Phase 2] Skipping embeddings (use_embeddings=False)")

    # ── Phase 3: Score all candidates ────────────────────────────────────────
    logger.info("[Phase 3] Scoring %d candidates...", len(candidates))
    t3 = time.perf_counter()

    scored: List[CandidateScore] = []
    for i, candidate in enumerate(candidates):
        cid = candidate.get("candidate_id", "")
        cand_emb = embedding_map.get(cid)

        cs = score_candidate(
            candidate=candidate,
            candidate_embedding=cand_emb,
            jd_embedding=jd_embedding,
        )
        scored.append(cs)

        if (i + 1) % 10000 == 0:
            logger.info("  Scored %d / %d candidates (%.1fs elapsed)",
                        i + 1, len(candidates), time.perf_counter() - t3)

    logger.info("  All candidates scored in %.1fs", time.perf_counter() - t3)

    # ── Phase 4: Sort and select top-N ───────────────────────────────────────
    logger.info("[Phase 4] Sorting and selecting top %d", config.TOP_N)
    # Primary: rounded score descending; secondary: candidate_id ascending (tie-break per spec)
    scored.sort(key=lambda cs: (-round(cs.final_score, 4), cs.candidate_id))
    top_scored = scored[:config.TOP_N]

    # Validate score is non-increasing
    for i in range(len(top_scored) - 1):
        if round(top_scored[i].final_score, 4) < round(top_scored[i + 1].final_score, 4):
            logger.error("Score ordering violation at rank %d vs %d!", i + 1, i + 2)

    # Build candidate lookup for explainer
    cand_lookup: Dict[str, Dict[str, Any]] = {c["candidate_id"]: c for c in candidates}

    # ── Phase 5: Generate reasoning strings ──────────────────────────────────
    logger.info("[Phase 5] Generating reasoning strings")
    rows: List[Dict[str, str]] = []
    for rank, cs in enumerate(top_scored, start=1):
        candidate = cand_lookup.get(cs.candidate_id, {})
        reasoning = generate_reasoning(candidate, cs, rank)

        # Round score to 4 decimal places
        score_val = round(cs.final_score, 4)

        rows.append({
            "candidate_id": cs.candidate_id,
            "rank": str(rank),
            "score": f"{score_val:.4f}",
            "reasoning": reasoning,
        })

    # Validate score non-increasing after rounding (tie-break by candidate_id)
    rows = _ensure_valid_scores(rows)

    # ── Phase 6: Write submission CSV ─────────────────────────────────────────
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("[Phase 6] Writing submission to %s", output_path)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
        writer.writeheader()
        writer.writerows(rows)

    total_time = time.perf_counter() - t0
    logger.info("═" * 60)
    logger.info("Pipeline complete in %.1fs", total_time)
    logger.info("Top-10 candidates:")
    for row in rows[:10]:
        logger.info("  Rank %s: %s (score=%s)", row["rank"], row["candidate_id"], row["score"])
    logger.info("Submission written to: %s", output_path)
    logger.info("═" * 60)

    if total_time > 300:
        logger.warning("Runtime %.1fs exceeds 5-minute budget!", total_time)


def _ensure_valid_scores(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Ensure scores are non-increasing by rank (with tie-break by candidate_id asc).
    If a score is higher than the previous rank's score (due to rounding),
    cap it to match the previous rank's score.
    """
    if not rows:
        return rows

    prev_score = float(rows[0]["score"])
    for i in range(1, len(rows)):
        current_score = float(rows[i]["score"])
        if current_score > prev_score:
            rows[i]["score"] = f"{prev_score:.4f}"
        else:
            prev_score = current_score

    return rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Candidate Ranking Pipeline")
    parser.add_argument("candidates", type=str, help="Path to candidates JSONL file")
    parser.add_argument("output", type=str, help="Path to output submission CSV")
    parser.add_argument("--no-embeddings", action="store_true", help="Skip text embeddings")
    args = parser.parse_args()
    
    run_pipeline(args.candidates, args.output, use_embeddings=not args.no_embeddings)
