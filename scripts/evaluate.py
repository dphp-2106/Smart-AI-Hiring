"""
Evaluation Harness for Candidate Ranking (MRR & NDCG@100).
Computes pseudo-ground-truth relevance based on strict criteria,
then evaluates the generated submission.csv against these judgments.
"""

import csv
import json
import math
import sys
from typing import Dict

def compute_pseudo_relevance(candidate: dict) -> float:
    """
    Compute a pseudo-ground-truth relevance score (0.0, 0.5, or 1.0).
    """
    # Import adversarial / disqualifier checks
    from src.features.adversarial_features import detect_honeypot, detect_jd_disqualifiers, detect_keyword_stuffer
    
    # 1. Disqualified / Honeypot -> 0.0
    if detect_honeypot(candidate)[0] or detect_jd_disqualifiers(candidate)[0] or detect_keyword_stuffer(candidate)[0]:
        return 0.0
        
    profile = candidate.get("profile", {})
    skills = candidate.get("skills", [])
    
    # 2. Perfect fit -> 1.0
    # Must have an AI-related title
    from src.config import AI_ENGINEER_TITLES, CORE_AI_SKILLS
    if profile.get("current_title") not in AI_ENGINEER_TITLES:
        return 0.5
        
    # Must have at least 5 years experience
    if profile.get("years_of_experience", 0) < 5.0:
        return 0.5
        
    # Must have some core AI skills
    skill_names = {s.get("name") for s in skills}
    if not (skill_names & CORE_AI_SKILLS):
        return 0.5
        
    # Must be in preferred location (India)
    country = profile.get("country", "").lower()
    if country not in {"india", "in"}:
        return 0.5
        
    return 1.0

def evaluate(submission_csv: str, candidates_jsonl: str):
    print("Loading candidates and computing pseudo-relevance...")
    relevance_map: Dict[str, float] = {}
    with open(candidates_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            cid = c.get("candidate_id")
            if cid:
                relevance_map[cid] = compute_pseudo_relevance(c)
                
    print("Reading submission...")
    ranked_candidates = []
    with open(submission_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row["candidate_id"]
            ranked_candidates.append(cid)
            
    # Compute MRR
    # Reciprocal rank of the first relevant candidate (relevance == 1.0)
    mrr = 0.0
    for i, cid in enumerate(ranked_candidates):
        if relevance_map.get(cid, 0.0) == 1.0:
            mrr = 1.0 / (i + 1)
            break
            
    # Compute NDCG@100
    # DCG
    dcg = 0.0
    for i, cid in enumerate(ranked_candidates[:100]):
        rel = relevance_map.get(cid, 0.0)
        dcg += (2**rel - 1) / math.log2(i + 2)
        
    # IDCG (Ideal DCG)
    # Sort all candidates by relevance descending
    ideal_rels = sorted(list(relevance_map.values()), reverse=True)
    idcg = 0.0
    for i, rel in enumerate(ideal_rels[:100]):
        idcg += (2**rel - 1) / math.log2(i + 2)
        
    ndcg = dcg / idcg if idcg > 0 else 0.0
    
    print("-" * 40)
    print(f"Evaluation Results:")
    print(f"MRR:        {mrr:.4f}")
    print(f"NDCG@100:   {ndcg:.4f}")
    print("-" * 40)
    
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python scripts/evaluate.py <submission.csv> <candidates.jsonl>")
        sys.exit(1)
    evaluate(sys.argv[1], sys.argv[2])
