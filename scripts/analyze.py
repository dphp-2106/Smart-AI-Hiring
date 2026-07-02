import json
import collections
import math
from datetime import datetime

DATA_PATH = r'c:\Users\krish\Downloads\[PUB] India_runs_data_and_ai_challenge\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge\candidates.jsonl'

candidates = []
with open(DATA_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            candidates.append(json.loads(line))

print(f"Total candidates: {len(candidates)}")

# AI/ML relevant skills from JD
AI_ML_SKILLS = {
    'Python', 'Machine Learning', 'Deep Learning', 'NLP', 'TensorFlow', 'PyTorch', 'scikit-learn',
    'Hugging Face', 'Fine-tuning LLMs', 'RAG', 'Milvus', 'Transformers', 'LoRA', 'QLoRA',
    'MLOps', 'Weights & Biases', 'XGBoost', 'LightGBM', 'Feature Engineering', 'Statistical Modeling',
    'Data Science', 'Image Classification', 'Object Detection', 'Speech Recognition', 'TTS', 'GANs',
    'BentoML', 'Apache Beam', 'Kubeflow', 'Databricks', 'BigQuery',
}

for c in candidates:
    c_skill_names = {s['name'] for s in c['skills']}
    c['_ai_skill_count'] = len(c_skill_names & AI_ML_SKILLS)
    c['_total_skill_count'] = len(c['skills'])

ai_skill_dist = collections.Counter(c['_ai_skill_count'] for c in candidates)
print('\nAI skill count distribution:')
for k in sorted(ai_skill_dist.keys()):
    print(f'  {k}: {ai_skill_dist[k]}')

# Honeypot detection
print('\n--- HONEYPOT DETECTION ---')
honeypot_flags = []
for c in candidates:
    flags = []

    # 1. career_months >> yoe
    total_career_months = sum(r['duration_months'] for r in c['career_history'])
    yoe = c['profile']['years_of_experience']
    if (total_career_months / 12) > (yoe + 4):
        flags.append(f'career_months={total_career_months/12:.1f}yr >> yoe={yoe}yr')

    # 2. Expert skill with 0 duration months
    for s in c['skills']:
        if s['proficiency'] == 'expert' and s.get('duration_months', 1) == 0:
            sname = s['name']
            flags.append(f'expert+0months: {sname}')

    # 3. Many expert skills claimed
    expert_count = sum(1 for s in c['skills'] if s['proficiency'] == 'expert')
    if expert_count >= 6:
        flags.append(f'many_experts: {expert_count}')

    # 4. All skills have 0 endorsements (keyword stuffing)
    if len(c['skills']) >= 12 and all(s['endorsements'] == 0 for s in c['skills']):
        flags.append(f'mass_0_endorsements: {len(c["skills"])} skills')

    # 5. Non-AI title with very high AI skill count
    non_ai_titles = {'Marketing Manager', 'Accountant', 'HR Manager', 'Content Writer', 
                      'Civil Engineer', 'Mechanical Engineer', 'Graphic Designer', 'Sales Executive',
                      'Customer Support', 'Operations Manager', 'Project Manager', 'Business Analyst'}
    if c['profile']['current_title'] in non_ai_titles and c['_ai_skill_count'] >= 8:
        flags.append(f'non-AI-title with {c["_ai_skill_count"]} AI skills: keyword_stuffer_suspect')

    if flags:
        honeypot_flags.append({
            'id': c['candidate_id'],
            'title': c['profile']['current_title'],
            'yoe': yoe,
            'flags': flags
        })

print(f"Suspected anomalous profiles: {len(honeypot_flags)}")
print("Sample (first 20):")
for h in honeypot_flags[:20]:
    print(f"  {h['id']} ({h['title']}, {h['yoe']}yr): {'; '.join(h['flags'])}")

# Stale candidates
now = datetime(2026, 7, 2)
stale_90 = 0
stale_180 = 0
for c in candidates:
    last_active = datetime.strptime(c['redrob_signals']['last_active_date'], '%Y-%m-%d')
    days_inactive = (now - last_active).days
    if days_inactive > 90:
        stale_90 += 1
    if days_inactive > 180:
        stale_180 += 1
print(f'\nCandidates inactive >90 days: {stale_90}')
print(f'Candidates inactive >180 days: {stale_180}')

# Salary distribution
salaries_min = [c['redrob_signals']['expected_salary_range_inr_lpa']['min'] for c in candidates]
salaries_max = [c['redrob_signals']['expected_salary_range_inr_lpa']['max'] for c in candidates]
print(f'\nSalary min: avg={sum(salaries_min)/len(salaries_min):.1f} LPA, min={min(salaries_min):.1f}, max={max(salaries_min):.1f}')
print(f'Salary max: avg={sum(salaries_max)/len(salaries_max):.1f} LPA, min={min(salaries_max):.1f}, max={max(salaries_max):.1f}')

# Notice period distribution
notices = [c['redrob_signals']['notice_period_days'] for c in candidates]
short_notice = sum(1 for n in notices if n <= 30)
print(f'\nNotice <=30 days: {short_notice} ({100*short_notice/len(candidates):.1f}%)')

# Response rate distribution
resp_rates = [c['redrob_signals']['recruiter_response_rate'] for c in candidates]
high_resp = sum(1 for r in resp_rates if r >= 0.5)
print(f'Response rate >=0.5: {high_resp} ({100*high_resp/len(candidates):.1f}%)')

# Completeness score
completeness = [c['redrob_signals']['profile_completeness_score'] for c in candidates]
print(f'Avg completeness: {sum(completeness)/len(completeness):.1f}%')

# AI/ML-specific titles
ai_titles = {'ML Engineer', 'Senior Machine Learning Engineer', 'AI Engineer', 'Data Scientist', 
             'Data Engineer', 'Junior ML Engineer', 'Backend Engineer', 'Software Engineer', 'Full Stack Developer'}
ai_title_candidates = [c for c in candidates if c['profile']['current_title'] in ai_titles]
print(f'\nCandidates with AI-adjacent titles: {len(ai_title_candidates)}')

# Check redrob signals table - skill assessment scores
has_assessments = sum(1 for c in candidates if c['redrob_signals']['skill_assessment_scores'])
print(f'Candidates with skill assessments: {has_assessments} ({100*has_assessments/len(candidates):.1f}%)')
