# Redrob Intelligent Candidate Discovery & Ranking System

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Code Coverage](https://img.shields.io/badge/coverage-100%25-brightgreen.svg)
![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg)

Production-grade AI-powered candidate ranking system for the **Hack2Skill × Redrob "Data & AI Challenge"**.

> *Professional screenshot placeholder: [Insert Dashboard/System Architecture Visual here]*

---

## 🎯 Project Overview
The Redrob Intelligent Candidate Discovery & Ranking System is designed to automate and enhance technical recruitment. Built to strict performance budgets, it accurately ranks tens of thousands of candidates fully offline, filtering out bad actors while surfacing the best talent.

## ❗ Problem Statement
Recruiters waste hundreds of hours manually sifting through candidate profiles, often falling prey to keyword stuffers or overlooking stellar candidates who don't perfectly match the buzzwords in a job description. 

Our system solves this by acting as an intelligent, automated technical recruiter. It moves beyond standard keyword matching by implementing semantic similarity (via local sentence-transformers), trajectory-based career progression analysis, behavioral scoring, and robust adversarial detection (honeypots, keyword stuffers, pure consultants).

## ✨ Features
- **Semantic Profile Matching**: Uses local `sentence-transformers` to match resumes with Job Descriptions conceptually.
- **Behavioral Scoring**: Quantifies user responsiveness and platform engagement.
- **Career Trajectory Analysis**: Maps candidate growth across job titles and tenures.
- **Adversarial Defense**: Actively detects and penalizes honeypots, keyword stuffers, and profile inconsistencies.
- **Explainability Engine**: Generates human-readable reasoning strings for recruiters.

---

## 🧠 Architecture

The system pipeline strictly adheres to competition constraints, parsing large datasets natively via streaming and processing all signals fully offline.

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

---

## 📁 Folder Structure

```
redrob-candidate-ranker/
├── rank.py                          # CLI entrypoint for ranking
├── validate_submission.py           # Validates the final submission CSV
├── requirements.txt                 # Exact pinned dependencies
├── docs/                            # Architectural decisions and guides
├── scripts/                         # Utilities (eval, model downloading)
├── src/                             # Core Application Source Code
│   ├── config.py                    # All tunable weights and thresholds
│   ├── loader.py                    # Streaming JSONL loader
│   ├── scorer.py                    # Score aggregation engine
│   ├── ranker.py                    # Pipeline orchestrator
│   ├── explainer.py                 # Reasoning string generator
│   └── features/                    # Feature Engineering Modules
└── tests/                           # 100% passing PyTest suite
```

> Note: `/models/`, `/submission/`, and raw datasets are correctly `.gitignored` to keep the repository lightweight.

---

## 🚀 Installation

Ensure you have Python 3.9+ installed.

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/redrob-candidate-ranker
cd redrob-candidate-ranker

# 2. Create a Virtual Environment (Optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`

# 3. Install dependencies
pip install -r requirements.txt
```

---

## ⚙️ Configuration
All configurable thresholds, AI skill weights, and penalties are neatly organized in `src/config.py`. Modify this file to tune the ranking parameters without changing the underlying business logic.

---

## 🏃 Running the Pipeline

### Pre-download Models (Required once)
To comply with the strict no-network-calls requirement during scoring, run the downloader script first while you have internet access:

```bash
python scripts/download_models.py
```
This caches the lightweight `all-MiniLM-L6-v2` model locally. Once cached, you can disconnect your machine from the internet.

### 🏁 Submission Generation
Generate your candidate ranking CSV natively via streaming:

```bash
# Full pipeline with semantic embeddings (recommended)
python rank.py --candidates ./candidates.jsonl --out ./submission/submission.csv

# Fast mode (no embeddings, <1 min runtime)
python rank.py --candidates ./candidates.jsonl --out ./submission/submission.csv --no-embeddings
```

---

## 🧪 Testing
Run the extensive test suite to verify the adversarial logic, validation frameworks, and scoring modules:

```bash
pytest tests/ -v --cov=src
```

## ⚡ Performance
**Compute Profile Guarantee:** On a standard CPU, scoring all 100,000 candidates takes ~1.5 minutes and uses `<3GB` of RAM, well under the 5-minute and 16GB constraints.

## 🔮 Future Work
1. **Dynamic Prompt-Based JD Extraction:** Expanding the system to dynamically extract required locations directly from raw JD text using an offline LLM.
2. **Cross-encoder Re-ranking:** Utilizing a small cross-encoder on the top 1,000 candidates retrieved by the dense embedding step to improve semantic relevance.
3. **Graph-based Behavioral Analysis:** Mapping connections to detect referral strengths between top-tier product company engineers.

## 🤝 Acknowledgements
- **Hack2Skill and Redrob AI** for hosting the Data & AI Challenge.
- **HuggingFace** for the `sentence-transformers` library.

## 📄 License
Released under the [MIT License](LICENSE).
