"""
Text-based semantic similarity features.
Encodes candidate free-text (summary + career descriptions) and JD text
using a compact sentence-transformer model, then computes cosine similarity.

Model: all-MiniLM-L6-v2 (80 MB, fast on CPU, 384-dim embeddings)
Strategy: Candidate text is pre-computed in batch; JD embedding is computed once.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src import config
from src.utils import clamp

logger = logging.getLogger(__name__)

# JD text used for embedding comparison
JD_TEXT = """
Senior AI Engineer role at Redrob AI (Series A startup). 5-9 years experience required.
Production experience with embeddings-based retrieval systems: sentence-transformers, 
OpenAI embeddings, BGE, E5. Vector databases: Pinecone, Weaviate, Qdrant, Milvus, 
OpenSearch, Elasticsearch, FAISS. Strong Python. Evaluation frameworks for ranking systems: 
NDCG, MRR, MAP. LLM fine-tuning: LoRA, QLoRA, PEFT. Learning-to-rank models: XGBoost, neural.
Retrieval, ranking, matching systems. NLP, information retrieval. Hybrid search.
Product-company experience required. Ship end-to-end ranking, search, recommendation systems.
Building AI-native talent intelligence platform. Candidate-JD matching at scale.
"""

_model = None
_jd_embedding: Optional[np.ndarray] = None
_model_load_attempted: bool = False


def _get_model():
    """Lazy-load the sentence transformer model (strictly local only)."""
    global _model, _model_load_attempted
    if _model_load_attempted:
        return _model
    _model_load_attempted = True
    try:
        from sentence_transformers import SentenceTransformer
        import os
        from src import config

        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        model_path = os.path.join(base_dir, "models", config.EMBEDDING_MODEL_NAME)
        
        if not os.path.exists(model_path):
            logger.error(
                "Embedding model not found at %s. Network downloads are disabled. "
                "Run `python scripts/download_models.py` first.", model_path
            )
            _model = None
            return _model

        logger.info("Loading embedding model from local cache: %s", model_path)
        # local_files_only=True ensures we never hit the Hugging Face Hub during ranking
        _model = SentenceTransformer(model_path, local_files_only=True)
        logger.info("Model loaded successfully from local cache")
    except ImportError:
        logger.warning("sentence-transformers not installed; text similarity disabled")
        _model = None
    except Exception as exc:
        logger.warning("Failed to load embedding model: %s; text similarity disabled", exc)
        _model = None
    return _model


def get_jd_embedding() -> Optional[np.ndarray]:
    """Compute and cache the JD embedding."""
    global _jd_embedding
    if _jd_embedding is None:
        model = _get_model()
        if model is not None:
            _jd_embedding = model.encode(JD_TEXT, normalize_embeddings=True)
            logger.info("JD embedding computed, shape: %s", _jd_embedding.shape)
    return _jd_embedding


def build_candidate_text(candidate: Dict[str, Any]) -> str:
    """
    Construct a representative text blob from candidate's free-text fields.
    
    Includes: headline, summary, career descriptions (most recent 3 roles).
    Truncated to MAX_TEXT_TOKENS characters to stay within model limits.
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])

    parts = []
    headline = profile.get("headline", "").strip()
    if headline:
        parts.append(f"Title: {headline}")

    summary = profile.get("summary", "").strip()
    if summary:
        parts.append(f"Summary: {summary[:800]}")

    # Use most recent 3 roles (most relevant signal)
    for role in career[:3]:
        title = role.get("title", "")
        company = role.get("company", "")
        desc = role.get("description", "")[:400]
        if desc:
            parts.append(f"Role: {title} at {company}. {desc}")

    # Append key skills as text context
    skills_text = ", ".join(
        s.get("name", "") for s in candidate.get("skills", [])
        if s.get("proficiency") in {"advanced", "expert"}
    )
    if skills_text:
        parts.append(f"Advanced/Expert skills: {skills_text}")

    text = " ".join(parts)
    # Approximate token truncation: ~4 chars per token
    max_chars = config.MAX_TEXT_TOKENS * 4
    return text[:max_chars]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two L2-normalized vectors."""
    # Both are already normalized if we use normalize_embeddings=True
    sim = float(np.dot(a, b))
    return clamp(sim, -1.0, 1.0)


def compute_text_embeddings_batch(
    candidates: List[Dict[str, Any]],
) -> Dict[str, np.ndarray]:
    """
    Compute text embeddings for a batch of candidates.
    
    Returns a dict mapping candidate_id → embedding vector.
    """
    model = _get_model()
    if model is None:
        logger.warning("No embedding model available; returning empty dict")
        return {}

    ids = [c["candidate_id"] for c in candidates]
    texts = [build_candidate_text(c) for c in candidates]

    logger.info("Computing embeddings for %d candidates...", len(candidates))
    embeddings = model.encode(
        texts,
        batch_size=config.EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    logger.info("Embeddings computed, shape: %s", embeddings.shape)

    return {cid: emb for cid, emb in zip(ids, embeddings)}


def compute_text_score_from_embedding(
    candidate_embedding: np.ndarray,
    jd_embedding: np.ndarray,
) -> float:
    """
    Compute final text similarity score [0, 1] from pre-computed embeddings.
    
    Cosine similarity is in [-1, 1]; we remap to [0, 1].
    """
    raw_sim = cosine_similarity(candidate_embedding, jd_embedding)
    # Remap [-1, 1] → [0, 1]
    return clamp((raw_sim + 1.0) / 2.0)


def compute_text_score_direct(candidate: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """
    Compute text similarity score directly (encodes candidate on the fly).
    Used when pre-computation isn't available.
    """
    model = _get_model()
    jd_emb = get_jd_embedding()

    if model is None or jd_emb is None:
        return 0.5, {"text_score": 0.5, "error": "model_unavailable"}

    candidate_text = build_candidate_text(candidate)
    candidate_emb = model.encode(candidate_text, normalize_embeddings=True)
    score = compute_text_score_from_embedding(candidate_emb, jd_emb)

    return score, {
        "text_score": score,
        "text_length_chars": len(candidate_text),
    }
