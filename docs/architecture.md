# Architecture Document

## High-Level Architecture
The Redrob Candidate Ranker is a high-throughput, completely offline AI processing pipeline. It loads 100K JSON records via a memory-efficient generator, extracts dense feature vectors, applies an ensemble of rule-based penalties and ML-based semantic matches, and synthesizes a final [0, 1] ranking score.

```mermaid
graph TD
    A[candidates.jsonl - 487MB] --> B[Streaming Loader - src/loader.py]
    
    subgraph "Feature Engineering (src/features)"
        B --> C1[Title Tiering & Relevance]
        B --> C2[AI Skill Extraction & Endorsements]
        B --> C3[Career Trajectory & YoY Growth]
        B --> C4[Education Tier Match]
        B --> C5[Location & Relocation Penalties]
        B --> C6[Redrob Behavioral Signals]
    end
    
    subgraph "Semantic Similarity (all-MiniLM-L6-v2)"
        B --> E1[Aggregate Career Text]
        E1 --> E2[SentenceTransformer Encode]
        E2 --> E3[Cosine Similarity vs JD]
    end
    
    subgraph "Adversarial Engine"
        B --> F1[Honeypot Detector]
        B --> F2[Keyword Stuffer Detector]
        B --> F3[Pure Consulting Filter]
    end
    
    C1 & C2 & C3 & C4 & C5 & C6 --> S[Scoring Engine - src/scorer.py]
    E3 --> S
    F1 & F2 & F3 -->|Multiplier Penalty| S
    
    S --> R[Ranking Engine - src/ranker.py]
    R -->|Sort by Score DESC, ID ASC| T[Top 100 Selection]
    T --> EX[Explainability Engine - src/explainer.py]
    EX --> OUT[submission/submission.csv]
```

## Component Data Flow

1. **Loader (`src/loader.py`)**: Uses a generator to load single JSON objects, preventing the 487MB file from fully residing in memory during parsing.
2. **Feature Extractors (`src/features/*.py`)**: Each feature module takes a raw candidate dictionary and returns a normalized `[0, 1]` score along with a breakdown dictionary for explainability.
3. **Semantic Pipeline (`src/features/text_features.py`)**: Batches the candidate texts into chunks of 512, feeding them through PyTorch and the `all-MiniLM-L6-v2` transformer. Runs entirely on CPU without network calls.
4. **Scorer (`src/scorer.py`)**: Computes the weighted sum of all signals. Hard-penalizes profiles triggering the adversarial engine (e.g., Honeypots receive a 0.1x multiplier).
5. **Explainer (`src/explainer.py`)**: Consumes the feature breakdowns of the Top 100 to formulate a human-readable English string explaining *why* the candidate was ranked.

## Scale and Constraints
- **Peak RAM**: ~2.8 GB
- **Throughput**: ~1,700 candidates per second (on CPU)
- **Network**: 0 bytes transmitted during ranking.
