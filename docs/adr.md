# Architecture Decision Record (ADR)
# Intelligent Candidate Ranking System

**Status:** Accepted  
**Date:** 2026-07-02  
**Deciders:** Engineering Team  

---

## Context

We need to rank 100,000 candidates for a Senior AI Engineer JD within 5 minutes on CPU with 16 GB RAM.
The system must be robust to adversarial profiles and produce explainable rankings.

---

## Decision: Multi-Signal Weighted Scoring with Sentence Embeddings

### Alternatives Considered

| Approach | NDCG Potential | CPU Time (100K) | RAM | Explainability | Adversarial Robustness |
|---|---|---|---|---|---|
| Pure TF-IDF/BM25 | Low | <30s | <1 GB | Medium | Very Poor |
| BM25 + Rule-based | Medium | <1 min | <2 GB | High | Poor |
| Dense embeddings only | Medium | 3-4 min | 6-8 GB | Low | Medium |
| Cross-encoder reranking | Very High | >30 min | >16 GB | Low | Low |
| **Multi-signal weighted + MiniLM** | **High** | **3-4 min** | **6-8 GB** | **High** | **High** |
| FAISS ANN + reranking | High | 4-5 min | 8-10 GB | Low | Medium |
| Learning-to-rank (XGBoost) | High | 5+ min | 8-12 GB | Medium | Medium |

### Rationale for Chosen Approach

1. **Explainability over black boxes:** The competition explicitly evaluates reasoning quality at Stage 4. A transparent weighted scoring formula lets us generate specific, honest reasoning ("core AI skills: Python, PyTorch, NLP; 7.0 yrs at product company").

2. **Adversarial robustness:** The JD warns "the right answer is not finding candidates whose skills section contains the most AI keywords." Purely embedding-based systems are vulnerable to this. Our multi-signal approach penalizes keyword-stuffed profiles explicitly.

3. **CPU time budget:** Cross-encoders (encode candidate×JD pair) would require 100K forward passes — impossible in 5 min. MiniLM-L6-v2 (80MB, 384-dim) encodes 100K texts in ~2-3 min on CPU in batch mode.

4. **Competition spec explicitly hints at this:** "Plan for a small ranker over precomputed features, indexes, or compact local models."

5. **Behavioral signals are uniquely important here:** The JD explicitly calls out that "a perfect-on-paper candidate who hasn't logged in for 6 months and has a 5% response rate is, for hiring purposes, not actually available." This requires explicit structured scoring, not just semantic similarity.

### Why NOT Cross-Encoder Reranking
- Would require 100K (candidate_text, JD_text) pairs through a BERT-based model
- ~10-50ms per pair on CPU = 17-83 minutes minimum for 100K candidates
- Blows the 5-minute constraint by 3-16×

### Why NOT FAISS-Only
- FAISS-ANN is fast but requires high-quality dense embeddings as the only signal
- No natural way to incorporate behavioral signals, adversarial flags, or location preferences
- Less explainable; harder to generate specific reasoning

### Why NOT Learning-to-Rank
- Requires ground-truth labels for training — we have no such labels
- Could construct proxy labels but would add significant complexity and uncertainty
- Not justified given the small marginal gain over a well-tuned weighted system

---

## Embedding Model: all-MiniLM-L6-v2

**Alternatives:**
- `all-mpnet-base-v2`: 420MB, better quality, too slow for 100K in 5 min
- `BGE-small-en`: 130MB, good quality, but requires QUERY/PASSAGE prompting
- `E5-small`: 134MB, similar to BGE, needs "query:" prefix
- **`all-MiniLM-L6-v2`**: 80MB, 384-dim, excellent quality-to-speed ratio, well-tested, no special prompting needed

Decision: **all-MiniLM-L6-v2** for its best balance of speed, size, and quality on CPU.

---

## Scoring Weight Justification

| Component | Weight | Rationale |
|---|---|---|
| title_relevance | 25% | Title is the single strongest discriminator. A "Marketing Manager" with AI skills is still not an AI engineer. This prevents keyword stuffing from overriding the most reliable signal. |
| skill_match | 20% | Second-strongest. Skills are verifiable and structured. Proficiency + endorsement + duration trust reduces gaming. |
| experience_quality | 15% | YoE sweet spot is clear (5-9yr); product vs consulting is explicit in JD. |
| text_similarity | 15% | Captures semantic fit of summary/career descriptions vs JD. Important for "plain language" candidates who may be strong but don't use buzzwords. |
| behavioral | 15% | JD-critical: availability and responsiveness are as important as paper fit for actual hiring. |
| education | 5% | Relevant but not decisive for a mid-senior role. IIT tier-1 provides a small signal. |
| location | 5% | India-preferred but not blocking; relocation considered. |

---

## Consequences

**Positive:**
- Transparent, auditable scoring that survives the Stage 5 defend-your-work interview
- Fast: <5 min on CPU with 16 GB RAM for 100K candidates
- Robust to keyword stuffing, honeypots, and consulting-heavy profiles
- Specific reasoning strings are naturally generated from feature breakdowns

**Negative:**
- Will miss some "plain language" strong candidates if their text embedding similarity is low (partially mitigated by other features)
- Weights are manually tuned, not learned from data (no ground-truth labels available)
- May miss subtle career-history signals that a cross-encoder would catch (accepted tradeoff for speed)
