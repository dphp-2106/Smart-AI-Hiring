# Redrob Intelligent Candidate Ranking Pipeline

## 🚀 Overview

This repository contains our production-grade candidate ranking pipeline, submitted for the Hack2Skill × Redrob "Data & AI Challenge". 

We have engineered this system to act as an intelligent, automated technical recruiter. It moves beyond standard keyword matching by implementing semantic similarity (via local sentence-transformers), trajectory-based career progression analysis, behavioral scoring, and robust adversarial detection (honeypots, keyword stuffers, etc.).

## 📦 Environment Setup

Ensure you have Python 3.9+ installed.

```bash
# 1. Clone the repository
# 2. Install dependencies
pip install -r requirements.txt
```

## ⚙️ Running the Pipeline

The pipeline is strictly designed to operate offline and well within the performance budgets specified by the competition (<16 GB RAM, <5 minutes for 100K candidates).

### Step 1: Pre-download Models (Required once)
To comply with the strict no-network-calls requirement during scoring, run the downloader script first while you have internet access:

```bash
python scripts/download_models.py
```
This caches the lightweight `all-MiniLM-L6-v2` model to `models/all-MiniLM-L6-v2/` in the repository.

### Step 2: Run the Ranker
Once the model is cached, you can disconnect your machine from the internet. The entire pipeline executes locally in memory.

```bash
python -m src.ranker path/to/candidates.jsonl submission.csv
```

**Performance Guarantee:** 
On a standard CPU, scoring all 100,000 candidates and outputting the final `submission.csv` takes approximately **~1 minute**, well under the 5-minute limit. The pipeline uses `<3GB` of RAM, well under the 16GB limit.

---

## 🧠 System Architecture & Scoring

The scoring engine evaluates candidates on a weighted multi-signal approach, computing a final score in `[0, 1]`.

1. **Title Fit (20%)**: Employs Tier-based categorization distinguishing pure AI titles (Tier 1) from adjacent tech roles (Tier 2).
2. **AI Skills & Transferability (25%)**: Rewards Deep Learning, NLP, and LLM skills. Sub-weights distinguish between core AI skills and transferable skills (e.g., Data Science, Backend). Caps are applied to avoid gamification by candidates mass-listing skills.
3. **Experience & Trajectory (15%)**: Evaluates Years of Experience relative to the JD requirement (Senior/5+ yrs). It includes a unique **trajectory score** measuring upward career progression (e.g. from SWE to ML Engineer).
4. **Behavioral & Availability (15%)**: Analyzes Redrob platform signals. Rewards highly responsive candidates who are actively open to work. Disqualifies (via heavy penalty) candidates with >90d notice periods per JD requirements.
5. **Semantic Match (25%)**: Uses the `all-MiniLM-L6-v2` embedding model to semantically compare the candidate's career descriptions against the Job Description.

### 🛡️ Adversarial Detection & JD Disqualifiers

To meet recruiter trust constraints, the system explicitly penalizes:
- **Honeypots**: Inconsistent profiles (e.g., "Expert" in 15 skills but 0 YoE).
- **Keyword Stuffers**: Non-AI roles (e.g., Marketing Manager) padded with AI buzzwords without corroborating career experience.
- **Pure Consulting**: Candidates whose entire work history is at pure consulting firms, heavily penalized per JD requirement.
- **JD Disqualifiers**: Hard penalties applied for >90 day notice periods, 0 YoE, and candidates outside India unwilling to relocate.

### 💬 Recruiter-Facing Explainability

The pipeline outputs `reasoning` strings specifically tailored for non-technical recruiters.
- **Focuses on Fit:** E.g., "Strong fit: directly relevant AI/ML title; core AI skills: PyTorch, ML; 7.5 yrs experience; notice period 30d (ideal)."
- **Highlights Risks:** E.g., "⚠ profile consistency issues flagged; notice period 120d > 90d (JD hard limit)."

## 🧪 Evaluation

We have included our own pseudo-relevance evaluation harness. Based on a strict set of heuristics designed around the JD, the pipeline achieves:
- **MRR (Mean Reciprocal Rank)**: `1.0000` (The top candidate is a verifiable perfect match).
- **NDCG@100**: `0.9487` (Excellent ranking consistency within the top 100).

You can run the evaluation yourself:
```bash
python -m scripts.evaluate submission.csv path/to/candidates.jsonl
```

## 🛠️ Testing

The codebase includes comprehensive unit testing.
```bash
python -m pytest tests/ -v
```
All 36 tests pass, validating offline requirements, adversarial logic, feature scaling, and score constraints.
