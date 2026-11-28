"""Generate a transparent, reproducible synthetic dataset for development only."""
from pathlib import Path
import random
import pandas as pd

SEED = 2026
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic_pairs.csv"

ROLE_SKILLS = {
    "data analyst": ["python", "sql", "excel", "power bi", "tableau", "statistics", "pandas", "data cleaning", "data visualization"],
    "machine learning intern": ["python", "machine learning", "pandas", "scikit-learn", "statistics", "numpy", "feature engineering", "model evaluation"],
    "software developer": ["python", "java", "git", "api", "testing", "debugging", "data structures", "sql", "documentation"],
    "cloud intern": ["linux", "networking", "aws", "azure", "docker", "git", "python", "cloud security"],
    "business analyst": ["excel", "sql", "requirements gathering", "communication", "power bi", "documentation", "process mapping", "stakeholder management"],
}
QUALS = ["bachelor's degree", "bachelor's in computer science", "diploma", "master's degree", "not specified"]

def make_dataset(n=900, seed=SEED):
    rng = random.Random(seed)
    all_skills = sorted({s for skills in ROLE_SKILLS.values() for s in skills})
    rows = []
    for idx in range(n):
        role = rng.choice(list(ROLE_SKILLS))
        required = rng.sample(ROLE_SKILLS[role], rng.randint(4, 7))
        # Vary overlap so both labels are represented.
        target_overlap = rng.choice([0.25, 0.4, 0.55, 0.7, 0.85, 1.0])
        keep_n = max(1, min(len(required), round(len(required) * target_overlap)))
        candidate = rng.sample(required, keep_n)
        candidate += rng.sample([s for s in all_skills if s not in required], k=2)
        rng.shuffle(candidate)
        years = rng.randint(0, 6)
        req_years = rng.choice([0, 1, 2, 3, 4])
        qual = rng.choice(QUALS)
        req_qual = rng.choice(["bachelor's degree", "relevant degree", "not specified"])
        resume = (
            f"Profile: {rng.choice(['student', 'graduate', 'professional'])}. "
            f"Skills include {', '.join(candidate)}. "
            f"Experience: {years} years. Qualification: {qual}. "
            f"Projects: {rng.choice(['dashboard development', 'data reporting', 'automation', 'team project'])}."
        )
        job = (
            f"{role.title()} opening. Required skills: {', '.join(required)}. "
            f"Minimum experience: {req_years} years. Required qualification: {req_qual}. "
            f"Work includes analysis, problem solving, and communicating outcomes."
        )
        overlap = len(set(candidate) & set(required)) / len(set(required))
        exp_ok = years >= req_years
        qual_ok = req_qual == "not specified" or qual in ["bachelor's degree", "bachelor's in computer science", "master's degree"]
        label = int(overlap >= 0.65 and exp_ok and qual_ok)
        rows.append({
            "pair_id": idx + 1, "resume": resume, "job_description": job, "role": role,
            "skill_overlap": round(overlap, 3), "experience_years": years,
            "required_experience": req_years, "qualification_ok": int(qual_ok), "label": label
        })
    return pd.DataFrame(rows)

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = make_dataset()
    df.to_csv(OUT, index=False)
    print(f"Generated {len(df)} synthetic pairs: {OUT}")
    print("Reminder: synthetic labels are rule-generated, not real hiring ground truth.")

if __name__ == "__main__":
    main()
