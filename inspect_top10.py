import json

DATA_PATH = r'c:\Users\krish\Downloads\[PUB] India_runs_data_and_ai_challenge\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge\candidates.jsonl'

top_ids = ['CAND_0018499', 'CAND_0071974', 'CAND_0050454', 'CAND_0064326', 'CAND_0027691',
           'CAND_0007009', 'CAND_0008425', 'CAND_0002025', 'CAND_0068811', 'CAND_0010257']

found = {}
with open(DATA_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        c = json.loads(line.strip())
        if c['candidate_id'] in top_ids:
            found[c['candidate_id']] = c

for cid in top_ids:
    c = found.get(cid, {})
    profile = c.get('profile', {})
    skills = c.get('skills', [])
    experts = [s for s in skills if s.get('proficiency') == 'expert']
    title = profile.get('current_title', 'N/A')
    yoe = profile.get('years_of_experience', 0)
    print(f'{cid}: {title}, {yoe}yr, {len(skills)} skills, {len(experts)} expert')
    if experts:
        for e in experts:
            print(f'   expert: {e["name"]} (months={e.get("duration_months",0)}, end={e.get("endorsements",0)})')
