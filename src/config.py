"""
Centralized configuration for the Redrob Candidate Ranking System.
All tunable weights, thresholds, and constants live here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Set

# ─────────────────────────────────────────────────────────────────────────────
# Scoring weights  (must sum to 1.0)
# ─────────────────────────────────────────────────────────────────────────────
SCORE_WEIGHTS: Dict[str, float] = {
    "title_relevance":    0.25,
    "skill_match":        0.20,
    "experience_quality": 0.20,
    "text_similarity":    0.15,
    "behavioral":         0.15,
    "education":          0.05,
}

assert abs(sum(SCORE_WEIGHTS.values()) - 1.0) < 1e-6, "Weights must sum to 1.0"

# ─────────────────────────────────────────────────────────────────────────────
# Penalty multipliers  (applied to final score)
# ─────────────────────────────────────────────────────────────────────────────
PENALTY_HONEYPOT: float = 0.10          # Impossible/adversarial profile
PENALTY_CONSULTING_ONLY: float = 0.70   # Pure consulting bg (TCS, Infosys, etc.)
PENALTY_STALE_INACTIVE: float = 0.85    # >180d inactive AND not open_to_work
PENALTY_KEYWORD_STUFFER: float = 0.80   # Non-AI title + mass AI keyword injection
PENALTY_LONG_NOTICE: float = 0.20       # Notice period >90 days (Disqualifier R2)
PENALTY_ZERO_YOE: float = 0.10          # 0 YoE for a senior role (Disqualifier R2)

# Location penalty tiers (R4)
PENALTY_LOCATION_TIER_1: float = 1.0    # India metro / preferred
PENALTY_LOCATION_TIER_2: float = 0.95   # India other
PENALTY_LOCATION_TIER_3: float = 0.80   # Non-India (willing to relocate)
PENALTY_LOCATION_TIER_4: float = 0.20   # Non-India (NOT willing to relocate - Disqualifier R2)

# ─────────────────────────────────────────────────────────────────────────────
# JD-specific constants
# ─────────────────────────────────────────────────────────────────────────────
JD_YOE_MIN: float = 5.0
JD_YOE_MAX: float = 9.0
JD_YOE_IDEAL_MIN: float = 6.0
JD_YOE_IDEAL_MAX: float = 8.0
JD_NOTICE_PREF_DAYS: int = 30           # Sub-30d is ideal; buyout up to 30d

# Core AI/ML skills explicitly required or strongly preferred by the JD
CORE_AI_SKILLS: FrozenSet[str] = frozenset({
    # Embeddings & retrieval
    "Sentence Transformers", "Embeddings", "FAISS", "Milvus", "Pinecone",
    "Qdrant", "Weaviate", "Elasticsearch", "OpenSearch",
    # ML frameworks
    "Python", "PyTorch", "TensorFlow", "scikit-learn", "JAX",
    # NLP / LLM
    "NLP", "Transformers", "Hugging Face", "Fine-tuning LLMs", "LoRA", "QLoRA",
    "PEFT", "BERT", "GPT", "LLM", "RAG",
    # Ranking / RecSys
    "XGBoost", "LightGBM", "Learning to Rank", "Recommendation Systems",
    "Information Retrieval", "BM25", "Search Engineering",
    # MLOps
    "MLOps", "Weights & Biases", "MLflow", "Kubeflow", "BentoML",
    # Data infra
    "Spark", "Airflow", "Kafka", "Databricks", "BigQuery",
    # Deep learning
    "Deep Learning", "Machine Learning", "Feature Engineering",
    "Statistical Modeling", "Data Science",
})

# Skills that are strongly preferred but not core
PREFERRED_AI_SKILLS: FrozenSet[str] = frozenset({
    "Docker", "Kubernetes", "FastAPI", "Flask", "Git", "CI/CD",
    "Apache Beam", "Dask", "Redis", "PostgreSQL", "SQL",
    "Image Classification", "Object Detection", "Speech Recognition",
    "GANs", "TTS", "Weights & Biases", "Statistical Modeling",
    "Milvus", "Annoy", "ScaNN",
})

# Pure consulting firms that the JD explicitly warns against
CONSULTING_FIRMS: FrozenSet[str] = frozenset({
    "TCS", "Tata Consultancy Services", "Infosys", "Wipro", "Accenture",
    "Cognizant", "Capgemini", "HCL Technologies", "HCL", "Tech Mahindra",
    "Mindtree",  # Now LTIMindtree
    "NIIT Technologies", "Hexaware", "Mphasis", "Syntel",
})

# Product companies signal true AI engineering exposure
PRODUCT_COMPANIES: FrozenSet[str] = frozenset({
    "Google", "Meta", "Microsoft", "Amazon", "Apple", "Netflix", "Uber",
    "Airbnb", "LinkedIn", "Twitter", "Stripe", "Databricks", "Snowflake",
    "OpenAI", "Anthropic", "Cohere", "Hugging Face", "Scale AI",
    "Swiggy", "Zomato", "PhonePe", "Razorpay", "Zepto", "Meesho",
    "Nykaa", "Cred", "BrowserStack", "Freshworks",
    "Initech", "Globex Inc", "Stark Industries",  # Synthetic product companies
})

# Transferable skills that give partial credit (R3)
TRANSFERABLE_SKILLS: Set[str] = {
    "Data Science", "Backend", "Analytics", "Data Engineering",
    "SQL", "Big Data", "Cloud Computing", "Java", "C++",
    "Software Engineering", "Mathematics", "Statistics"
}

# Titles that are directly AI/ML relevant (tier 1 match)
AI_ENGINEER_TITLES: FrozenSet[str] = frozenset({
    "ML Engineer", "Senior ML Engineer", "Machine Learning Engineer",
    "Senior Machine Learning Engineer", "Junior ML Engineer",
    "AI Engineer", "Senior AI Engineer", "Applied ML Engineer",
    "Applied Scientist", "Research Scientist", "Data Scientist",
    "Senior Data Scientist", "NLP Engineer", "Senior NLP Engineer",
    "Recommendation Systems Engineer", "Search Engineer",
    "MLOps Engineer", "AI Research Engineer",
    "Data Engineer",  # Strong infra background, bonus in this JD
})

# Titles that are partially adjacent (tier 2 match — lower score but not zero)
ADJACENT_TITLES: FrozenSet[str] = frozenset({
    "Software Engineer", "Senior Software Engineer", "Backend Engineer",
    "Full Stack Developer", "Full Stack Engineer",
    "Cloud Engineer", "DevOps Engineer", "Platform Engineer",
    "Mobile Developer", ".NET Developer", "Frontend Engineer",
})

# Titles that signal non-fit — the JD's explicit "not a match"
NON_AI_TITLES: FrozenSet[str] = frozenset({
    "Marketing Manager", "HR Manager", "Accountant", "Content Writer",
    "Civil Engineer", "Mechanical Engineer", "Graphic Designer",
    "Sales Executive", "Customer Support", "Operations Manager",
    "Project Manager", "Business Analyst",
})

# Preferred Indian cities for this role
PREFERRED_CITIES: FrozenSet[str] = frozenset({
    "Pune", "Noida", "Gurgaon", "Gurugram", "Delhi", "New Delhi",
    "NCR", "Mumbai", "Hyderabad", "Bengaluru", "Bangalore",
})

# ─────────────────────────────────────────────────────────────────────────────
# Adversarial detection thresholds
# ─────────────────────────────────────────────────────────────────────────────
HONEYPOT_CAREER_MONTHS_EXCESS: float = 4.0   # career months > yoe + N years → flag
HONEYPOT_MIN_EXPERTS_FLAG: int = 6           # ≥N expert proficiencies → suspicious
HONEYPOT_EXPERT_ZERO_MONTHS: bool = True     # expert skill with 0 months → flag
HONEYPOT_MASS_ZERO_ENDORSEMENTS_MIN: int = 12  # ≥N skills ALL with 0 endorsements

KEYWORD_STUFFER_NON_AI_TITLE_AI_SKILLS: int = 7  # non-AI title with ≥N AI skills

# ─────────────────────────────────────────────────────────────────────────────
# Behavioral signal thresholds
# ─────────────────────────────────────────────────────────────────────────────
STALE_INACTIVE_DAYS: int = 180
HIGH_RESPONSE_RATE: float = 0.5
LOW_RESPONSE_RATE: float = 0.2

# ─────────────────────────────────────────────────────────────────────────────
# Semantic model
# ─────────────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"  # 80MB, CPU-fast, 384-dim
EMBEDDING_BATCH_SIZE: int = 512
MAX_TEXT_TOKENS: int = 512

# ─────────────────────────────────────────────────────────────────────────────
# Submission constants
# ─────────────────────────────────────────────────────────────────────────────
TOP_N: int = 100
RANDOM_SEED: int = 42
