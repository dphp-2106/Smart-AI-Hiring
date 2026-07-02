"""
FastAPI REST API layer for the Redrob Candidate Ranking System.

Endpoints:
    POST /rank        — Rank a batch of candidates against the JD
    GET  /health      — Health check
    GET  /config      — Return current scoring weights

Note: This API is for demonstration and integration purposes.
The competition submission itself is generated via rank.py CLI.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.scorer import score_candidate, CandidateScore
from src.explainer import generate_reasoning
from src import config
from src.utils import setup_logging

logger = setup_logging()

app = FastAPI(
    title="Redrob Candidate Ranking API",
    description="AI-powered candidate ranking system for intelligent talent discovery",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


# ─── Request / Response Models ────────────────────────────────────────────────

class RankRequest(BaseModel):
    candidates: List[Dict[str, Any]] = Field(
        ...,
        description="List of candidate dicts matching the Redrob candidate schema",
        min_length=1,
        max_length=1000,
    )
    top_n: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Number of top candidates to return",
    )


class RankedCandidate(BaseModel):
    candidate_id: str
    rank: int
    score: float
    reasoning: str
    component_scores: Dict[str, float]


class RankResponse(BaseModel):
    total_candidates: int
    ranked: List[RankedCandidate]
    processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    version: str


class ConfigResponse(BaseModel):
    scoring_weights: Dict[str, float]
    top_n: int
    embedding_model: str


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="healthy", version="1.0.0")


@app.get("/config", response_model=ConfigResponse, tags=["System"])
async def get_config() -> ConfigResponse:
    """Return current scoring configuration."""
    return ConfigResponse(
        scoring_weights=config.SCORE_WEIGHTS,
        top_n=config.TOP_N,
        embedding_model=config.EMBEDDING_MODEL_NAME,
    )


@app.post("/rank", response_model=RankResponse, tags=["Ranking"])
async def rank_candidates(request: RankRequest) -> RankResponse:
    """
    Rank a batch of candidates against the JD.

    Returns the top_n candidates sorted by fit score (descending).
    """
    t0 = time.perf_counter()
    candidates = request.candidates
    top_n = min(request.top_n, len(candidates))

    if not candidates:
        raise HTTPException(status_code=400, detail="No candidates provided")

    # Score all candidates
    scored: List[CandidateScore] = []
    for c in candidates:
        try:
            cs = score_candidate(c)
            scored.append(cs)
        except Exception as exc:
            logger.warning("Error scoring candidate %s: %s", c.get("candidate_id", "?"), exc)

    # Sort and select top N
    scored.sort(key=lambda cs: (-cs.final_score, cs.candidate_id))
    top_scored = scored[:top_n]

    # Build candidate lookup for explainer
    cand_lookup = {c.get("candidate_id", ""): c for c in candidates}

    # Generate response
    ranked = []
    for rank, cs in enumerate(top_scored, start=1):
        candidate = cand_lookup.get(cs.candidate_id, {})
        reasoning = generate_reasoning(candidate, cs, rank)
        ranked.append(
            RankedCandidate(
                candidate_id=cs.candidate_id,
                rank=rank,
                score=round(cs.final_score, 4),
                reasoning=reasoning,
                component_scores={
                    "title_relevance": round(cs.title_score, 4),
                    "skill_match": round(cs.skill_score, 4),
                    "experience_quality": round(cs.experience_score, 4),
                    "text_similarity": round(cs.text_score, 4),
                    "behavioral": round(cs.behavioral_score, 4),
                    "education": round(cs.education_score, 4),
                    "location": round(cs.location_score, 4),
                },
            )
        )

    processing_ms = (time.perf_counter() - t0) * 1000

    return RankResponse(
        total_candidates=len(candidates),
        ranked=ranked,
        processing_time_ms=round(processing_ms, 2),
    )


@app.get("/candidates/{candidate_id}/explanation", tags=["Explainability"])
async def explain_candidate(
    candidate_id: str,
    candidate: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """
    Return a detailed explanation of a candidate's score breakdown.
    (In a production system, this would look up the candidate by ID from a database.)
    """
    raise HTTPException(
        status_code=501,
        detail="Candidate lookup not implemented in demo mode. Use POST /rank with a single candidate.",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
