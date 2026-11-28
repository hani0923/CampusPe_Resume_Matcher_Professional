"""Prediction API and transparent skill/experience/qualification explanations."""
from pathlib import Path
import re
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "selected_pipeline.joblib"
SKILLS = sorted(set([
    "python", "java", "sql", "excel", "power bi", "tableau", "statistics", "pandas",
    "data cleaning", "data visualization", "machine learning", "scikit-learn", "numpy",
    "feature engineering", "model evaluation", "git", "api", "testing", "debugging",
    "data structures", "documentation", "linux", "networking", "aws", "azure", "docker",
    "cloud security", "requirements gathering", "communication", "process mapping",
    "stakeholder management"
]), key=len, reverse=True)

def extract_skills(text):
    text = (text or "").lower()
    found = []
    for skill in SKILLS:
        if re.search(r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])", text):
            found.append(skill)
    return sorted(set(found))

def extract_years(text):
    m = re.search(r"(\d+(?:\.\d+)?)\s*\+?\s*years?", (text or "").lower())
    return float(m.group(1)) if m else None

def explain(resume, job):
    rs, js = set(extract_skills(resume)), set(extract_skills(job))
    return sorted(rs & js), sorted(js - rs)

def predict(resume, job_description):
    """Return a JSON-serializable dictionary for a resume and job description."""
    if not (resume or "").strip() or not (job_description or "").strip():
        raise ValueError("Both resume and job description are required.")
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model missing. Run: python src/run_pipeline.py")
    pipeline = joblib.load(MODEL_PATH)
    pair = str(resume) + " [JOB] " + str(job_description)
    predicted = int(pipeline.predict([pair])[0])
    if hasattr(pipeline, "predict_proba"):
        score = float(pipeline.predict_proba([pair])[0][1])
    else:
        decision = float(pipeline.decision_function([pair])[0])
        score = 1 / (1 + __import__("math").exp(-max(-30, min(30, decision))))
    matched, missing = explain(resume, job_description)
    r_years, j_years = extract_years(resume), extract_years(job_description)
    degree_terms = ["bachelor's degree", "bachelor's", "bachelor", "master's degree", "master's", "master", "diploma", "phd", "degree"]
    resume_lower, job_lower = (resume or "").lower(), (job_description or "").lower()
    resume_quals = sorted({term for term in degree_terms if term in resume_lower})
    job_quals = sorted({term for term in degree_terms if term in job_lower})
    if not job_quals:
        qualification_note = "No clear qualification keyword detected in the job description; verify manually."
    elif set(resume_quals) & set(job_quals):
        qualification_note = "Some qualification keywords appear in both texts; verify the exact credential and requirement manually."
    else:
        qualification_note = "Could not confirm a matching qualification keyword in the resume; this is not proof the candidate lacks it."
    return {
        "matching_score": round(score * 100, 1),
        "suitability": "Suitable" if score >= 0.70 else "Partially Suitable" if score >= 0.40 else "Unsuitable",
        "matched_skills": matched,
        "missing_listed_skills": missing,
        "experience_assessment": {
            "resume_years_mentioned": r_years,
            "job_years_mentioned": j_years,
            "note": "Text extraction is approximate; missing information is not a confirmed mismatch."
        },
        "qualification_assessment": qualification_note,
        "prediction_explanation": "Score is an uncalibrated model output from synthetic training data. Skill lists are vocabulary-based and may miss context.",
    }
