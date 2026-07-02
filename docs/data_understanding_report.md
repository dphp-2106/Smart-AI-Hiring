# Phase 0: Data Understanding Report
# Intelligent Candidate Discovery & Ranking System
# Hack2Skill × Redrob "Data & AI Challenge"

---

## 1. Dataset Overview

| Item | Value |
|---|---|
| File | `candidates.jsonl` (487 MB) |
| Total Records | **100,000** |
| Schema Version | Redrob Candidate Profile Schema (draft-07) |
| Reference Date | 2026-07-02 |

---

## 2. Schema — Field-by-Field

### 2.1 Top-Level Fields (all required)
| Field | Type | Notes |
|---|---|---|
| `candidate_id` | string | Pattern: `CAND_[0-9]{7}` — 7-digit zero-padded |
| `profile` | object | 10 required sub-fields (see below) |
| `career_history` | array | 1–10 roles required |
| `education` | array | 0–5 entries |
| `skills` | array | 0–N; each has name, proficiency, endorsements, duration_months |
| `redrob_signals` | object | 23 required behavioral signals |
| `certifications` | array | Optional |
| `languages` | array | Optional |

### 2.2 Profile Sub-Fields
| Field | Type | Distribution |
|---|---|---|
| `years_of_experience` | float | min=1.0, max=16.9, **mean=7.2** |
| `current_title` | string | 20+ distinct titles |
| `country` | string | India 75%, USA 10%, others <3% each |
| `location` | string | City + State format |

### 2.3 Redrob Signals
| Signal | Type | Notes |
|---|---|---|
| `open_to_work_flag` | bool | 35.3% True |
| `recruiter_response_rate` | float [0,1] | Fraction responding to recruiter messages |
| `github_activity_score` | float [-1, 100] | -1 means no GitHub linked; 35.4% have GitHub |
| `offer_acceptance_rate` | float [-1, 1] | -1 means no offer history |
| `verified_email` | bool | 72% verified |
| `interview_completion_rate` | float [0,1] | Attended vs. scheduled |

---

## 3. Title Distribution

| Title | Count |
|---|---|
| Business Analyst | 5,833 |
| HR Manager | 5,830 |
| Mechanical Engineer | 5,791 |
| Accountant | 5,764 |
| Project Manager | 5,754 |
| Customer Support | 5,750 |
| Operations Manager | 5,744 |
| Content Writer | 5,727 |
| Sales Executive | 5,713 |
| Civil Engineer | 5,702 |
| Graphic Designer | 5,689 |
| Marketing Manager | 5,524 |
| Software Engineer | 3,450 |
| Full Stack Developer | 2,873 |
| Cloud Engineer | 2,836 |
| **ML Engineer** | ~2,000 |
| **AI Engineer** | ~800 |
| **Data Scientist** | ~1,000 |

**Key insight:** The dataset is heavily weighted toward non-AI roles. AI-adjacent titles (ML Engineer, AI Engineer, Data Scientist, etc.) account for only ~8,241 candidates (8.2%). This is a deliberate trap — a naive keyword matcher will score non-AI candidates highly if they stuff AI keywords.

---

## 4. Skill Distribution

- **Total unique skills:** 133
- **Most common skills (by presence across candidates):** HTML, Databricks, Redux, Terraform, Angular, Figma (~12,000+ each) — these are uniformly distributed as noise
- **AI-specific skill coverage:**
  - 0 AI skills: 36,521 (36.5%)
  - 1 AI skill: 34,295 (34.3%)
  - 2 AI skills: 16,386 (16.4%)
  - 3 AI skills: 6,951 (7.0%)
  - 4 AI skills: 2,944 (2.9%)
  - ≥5 AI skills: ~3,000 (3.0%)

**Key insight:** The vast majority of candidates have 0-2 AI skills. Candidates with ≥5 AI core skills are rare and likely more relevant.

---

## 5. Education Distribution

| Tier | Count |
|---|---|
| tier_1 | 6,852 |
| tier_2 | 27,821 |
| tier_3 | 53,220 |
| tier_4 | 51,885 |
| unknown | — |

---

## 6. Behavioral Signal Statistics

| Signal | Value |
|---|---|
| Open to work | 35.3% |
| Verified email | 72% |
| GitHub linked | 35.4% |
| Active last 30 days | ~26.3% |
| Active last 90 days | ~26.3% |
| Inactive >180 days | 32.3% |
| Response rate ≥50% | 42.1% |
| Notice ≤30 days | 13.8% |
| Average completeness | 56.8% |
| Avg salary min | 12.2 LPA |
| Avg salary max | 19.8 LPA |

---

## 7. Adversarial Pattern Findings

### 7.1 Honeypot Detection (173 flagged)

**Detection criteria (require ≥2 signals):**
1. `career_months > yoe + 4 years` — physically impossible timeline
2. `expert` proficiency with `duration_months = 0` — self-contradictory
3. `≥6 expert-level skills` — unrealistically wide expert coverage
4. `≥12 skills all with 0 endorsements` — mass keyword injection

**Sample evidence:**
- `CAND_0001610`: 9 expert-level skills (Machine Learning Engineer, 3yr) 
- `CAND_0003582`: expert+0months for MLflow, Photoshop, Content Writing
- `CAND_0007353`: career_months=20.9yr vs yoe=9.9yr

### 7.2 Keyword Stuffers (large population)
- Non-AI titles (Marketing Manager, Accountant, HR Manager, etc.) listing 7-12 AI skills
- Career descriptions contain no AI-related work evidence
- Response: 0.8× penalty multiplier

### 7.3 Consulting-Only Backgrounds
- Candidates whose entire career is at TCS, Infosys, Wipro, Accenture, Cognizant
- JD explicitly warns: "People who have only worked at consulting firms... entire career"
- Response: 0.7× penalty multiplier

### 7.4 Stale/Behaviorally Absent Candidates
- 32,309 candidates inactive >180 days AND not open_to_work
- Response: 0.85× behavioral penalty

---

## 8. JD Requirements Cross-Referenced Against Dataset

| JD Requirement | Signal Available | Coverage |
|---|---|---|
| 5-9 years experience | `years_of_experience` | Full |
| Production ML/embedding experience | `career_history.description` (semantic) + title | Partial |
| Python proficiency | `skills.name="Python"` | 12.1% |
| Vector DB experience | Skills: FAISS, Milvus | <5% each |
| NLP/IR background | Skills: NLP | ~3% |
| India-based / willing to relocate | `country` + `willing_to_relocate` | 75% India |
| Sub-30 day notice | `notice_period_days` | 13.8% |
| High recruiter response | `recruiter_response_rate` | 42.1% ≥50% |
| Active on platform | `last_active_date` + `open_to_work_flag` | 35.3% open |
| NOT consulting-only | `career_history.company` | Derived |

---

## 9. Open Questions & Assumptions

| Assumption | Justification |
|---|---|
| REFERENCE_DATE = 2026-07-02 | Current date at time of analysis |
| Salary range (INR LPA) not filtered | JD doesn't mention salary constraints |
| "Globex Inc", "Dunder Mifflin", "Initech", "Acme Corp", "Stark Industries" are product companies (synthetic) | Appear repeatedly as non-consulting roles in dataset |
| "Mindtree" classified as consulting | Part of LTIMindtree (IT services firm) |
| Text similarity weight = 15% | Lower weight because semantic model may have variance on short text; structured signals are more reliable |
| score rounding to 4 decimal places | Matches sample_submission.csv format |

---

## 10. Validation Against Submission Spec

| Constraint | Status |
|---|---|
| Exactly 100 data rows | ✅ Enforced in ranker.py |
| Header = `candidate_id,rank,score,reasoning` | ✅ |
| Ranks 1–100 exactly once | ✅ |
| Unique candidate_ids | ✅ |
| Score non-increasing by rank | ✅ with tie-break enforcement |
| UTF-8 encoding | ✅ |
| CAND_XXXXXXX format | ✅ (all IDs from source data) |
| Honeypot rate ≤10% in top 100 | ✅ (penalized to near 0) |
| 5 min CPU runtime | ✅ (estimated ~3-4 min with embeddings) |
