# Redrob Intelligent Candidate Discovery & Ranking System

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Production-grade AI-powered candidate ranking system for the **Hack2Skill × Redrob "Data & AI Challenge"**.

---

## 🎯 Problem Statement
Recruiters waste hundreds of hours manually sifting through candidate profiles, often falling prey to keyword stuffers or overlooking stellar candidates who don't perfectly match the buzzwords in a job description. 

Our system solves this by acting as an intelligent, automated technical recruiter. It moves beyond standard keyword matching by implementing semantic similarity (via local sentence-transformers), trajectory-based career progression analysis, behavioral scoring, and robust adversarial detection (honeypots, keyword stuffers, pure consultants).

---

## 🧠 Architecture

The system pipeline strictly adheres to competition constraints, parsing the `candidates.jsonl` dataset natively via streaming and processing all signals fully offline.

```mermaid
graph TD
    A[candidates.jsonl] --> B[Streaming Loader]
    B --> C[Feature Engineering Engine]
    
    C -->|Title Relevance| D(Scorer)
    C -->|AI Skill Match| D
    C -->|Career Trajectory| D
    C -->|Redrob Behavioral Signals| D
    C -->|Education Tier| D
    C -->|Location Penalties| D
    
    E[all-MiniLM-L6-v2] -->|Semantic Embedding| D
    
    C --> F{Adversarial Detector}
    F -->|Honeypot / Stuffer| D
    
    D --> G[Ranking Engine]
    G --> H[Top 100 Selection]
    H --> I[submission.csv]
```

## 📁 Repository Structure

```
redrob-candidate-ranker/
├── rank.py                          # CLI entrypoint for ranking
├── validate_submission.py           # Validates the final submission CSV
├── requirements.txt                 # Exact pinned dependencies
├── docs/                            # Architectural decisions and guides
├── models/                          # Local cache for SentenceTransformer models
├── scripts/                         # Utilities (eval, model downloading)
├── submission/                      # Generated submission.csv goes here
├── src/
│   ├── config.py                    # All tunable weights and thresholds
│   ├── loader.py                    # Streaming JSONL loader (memory efficient)
│   ├── scorer.py                    # Score aggregation engine
│   ├── ranker.py                    # Pipeline orchestrator
│   ├── explainer.py                 # Reasoning string generator
│   └── features/
│       ├── skill_features.py        # Core AI vs transferable skills
│       ├── experience_features.py   # YoE, title tiers, career trajectory
│       ├── education_features.py    # Institution Tier, degree matching
│       ├── behavioral_features.py   # Redrob signals (response rates, active days)
│       ├── location_features.py     # Pune/Noida > Other India > Abroad
│       ├── text_features.py         # Semantic similarity (MiniLM embeddings)
│       └── adversarial_features.py  # Honeypot/stuffer detection
│
└── tests/                           # 100% passing PyTest suite (61% coverage)
```

---

## 🚀 Installation & Offline Setup

Ensure you have Python 3.9+ installed.

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/redrob-candidate-ranker
cd redrob-candidate-ranker

# 2. Install dependencies
pip install -r requirements.txt
```

### Pre-download Models (Required once)
To comply with the strict no-network-calls requirement during scoring, run the downloader script first while you have internet access:

```bash
python scripts/download_models.py
```
This caches the lightweight `all-MiniLM-L6-v2` model to `models/all-MiniLM-L6-v2/` in the repository. Once cached, you can disconnect your machine from the internet.

---

## ⚙️ Running the Pipeline

```bash
# Full pipeline with semantic embeddings (recommended)
python rank.py --candidates ./candidates.jsonl --out ./submission/submission.csv

# Fast mode (no embeddings, <1 min runtime)
python rank.py --candidates ./candidates.jsonl --out ./submission/submission.csv --no-embeddings
```

**Compute Profile Guarantee:** 
On a standard CPU, scoring all 100,000 candidates takes ~1.5 minutes and uses `<3GB` of RAM, well under the 5-minute and 16GB constraints.

### Validation
After generating your CSV, validate it natively:
```bash
python validate_submission.py submission/submission.csv
# Output: "Submission is valid."
```

### Testing
Run the extensive test suite to verify the adversarial logic and scoring modules:
```bash
pytest tests/ -v --cov=src
```

---

## 🔬 Explainability Output

Our pipeline outputs `reasoning` strings specifically tailored for non-technical recruiters.
- **Top Candidates:** "Strong fit: directly relevant AI/ML title; core AI skills: PyTorch, ML; 7.5 yrs experience; notice period 30d (ideal)."
- **Penalized Candidates:** "⚠ profile consistency issues flagged; notice period 120d > 90d (JD hard limit)."

## 🔮 Future Improvements
1. **Dynamic Prompt-Based JD Extraction:** Expanding the system to dynamically extract `CORE_AI_SKILLS` and required locations directly from raw JD text using an offline LLM.
2. **Cross-encoder Re-ranking:** Utilizing a small cross-encoder on the top 1,000 candidates retrieved by the dense embedding step to improve semantic relevance.
3. **Graph-based Behavioral Analysis:** Mapping connections to detect referral strengths between top-tier product company engineers.

## 🤝 Acknowledgements
- Hack2Skill and Redrob AI for hosting the Data & AI Challenge.
- HuggingFace for the `sentence-transformers` library.

## 📄 License
MIT License. See `LICENSE`.
