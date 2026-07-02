# Presentation Outline: Redrob Candidate Discovery

**Slide 1: Title**
- Title: Redrob Intelligent Candidate Discovery & Ranking System
- Subtitle: Hack2Skill × Redrob Data & AI Challenge
- Team Name

**Slide 2: The Problem**
- **Manual Sifting is Broken:** Recruiters waste hours manually matching JDs to candidates.
- **The Keyword Trap:** 10+ years experienced "Marketing Managers" stuff resumes with "PyTorch" to bypass filters.
- **The Ghosting Problem:** "Perfect" candidates who haven't logged in for 18 months are practically useless to recruiters.

**Slide 3: Our Solution**
- A high-throughput, offline-first AI recruiter.
- Moves beyond keyword matching to **Semantic Text Matching** and **Career Trajectory Analysis**.
- Incorporates **Behavioral Availability** to ensure ranked candidates are highly likely to respond.

**Slide 4: High-Level Architecture**
- *(Insert Mermaid Architecture Diagram here)*
- Streaming JSONL loader (peaks at <3GB RAM).
- Modular Feature extractors (Title, Skills, Experience, Education, Behavioral).
- Local dense embedding network (all-MiniLM-L6-v2).

**Slide 5: The Feature Pipeline**
- **Title Relevance (25%)**: Tier 1 (AI/ML) vs Tier 2 (Data Science/Backend).
- **Core AI Skills (20%)**: Emphasizes deeply technical endorsements (Pinecone, QLoRA) over superficial mentions.
- **Experience Quality (15%)**: Maps exactly to the JD's 5-9 year sweet spot and product-company exposure.

**Slide 6: Behavioral & Semantic Scoring**
- **Behavioral (15%)**: Active within 7 days, open to work, high response rate, and <30 day notice period = 100% score.
- **Semantic (15%)**: Cosine similarity against a synthetic "Perfect Candidate" JD using SentenceTransformers.
- **Location & Education (10%)**: Preferential scoring for Pune/Noida and Tier-1 universities.

**Slide 7: Adversarial Defense Mechanism**
- **Honeypot Filter**: Detects "Experts" with 0 career months or missing logical endorsements.
- **Keyword Stuffers**: Identifies non-technical roles flooded with AI buzzwords.
- **Pure Consulting Filter**: Penalizes candidates strictly at TCS/Infosys per JD instructions.
- *Action*: Imposes massive `0.1x - 0.7x` score multipliers.

**Slide 8: Explainability for Recruiters**
- A rank is useless without context.
- Our pipeline features an Explainability Engine that generates human-readable reasoning.
- *Example*: "Strong fit: directly relevant AI/ML title; core AI skills; 7.5 yrs experience; notice period 30d (ideal)."

**Slide 9: Performance & Constraints**
- **Speed**: Ranks 100,000 candidates in ~58 seconds on a standard CPU.
- **Efficiency**: Peak RAM usage at 2.8 GB.
- **Compliance**: 0 network calls during execution. 100% deterministic (locked seeds).

**Slide 10: Results**
- Evaluated on provided adversarial dataset.
- Top 100 selection successfully pushes down all honeypots and consulting-only profiles.
- Validated output format fully compliant with Hack2Skill validators.

**Slide 11: Future Scope**
- Implement an offline LLM to dynamically extract requirements directly from raw JD text.
- Build a dual-encoder/cross-encoder pipeline for higher precision semantic re-ranking on the top 1000 candidates.

**Slide 12: Demo & Q&A**
- Brief terminal demo running `rank.py` and outputting `submission.csv`.
- Q&A.
