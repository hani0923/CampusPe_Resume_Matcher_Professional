from pathlib import Path
import streamlit as st
from pypdf import PdfReader
from src.matching import predict

st.set_page_config(page_title="Resume–Job Fit Analyzer", page_icon="📄", layout="centered")
st.title("Resume–Job Fit Analyzer")
st.caption("Prototype for learning and evaluation — not a hiring decision tool.")
uploaded = st.file_uploader("Resume PDF (optional)", type=["pdf"])
pdf_text = ""
if uploaded:
    try:
        pdf_text = "\n".join(p.extract_text() or "" for p in PdfReader(uploaded).pages)
    except Exception:
        st.error("Could not extract PDF text. Please paste the resume text instead.")
resume = st.text_area("Resume text", value=pdf_text, height=190)
job = st.text_area("Job description", height=190)
if st.button("Analyze match", type="primary"):
    try:
        result = predict(resume, job)
        st.metric("Estimated match score", f'{result["matching_score"]}/100')
        st.write("**Suitability:**", result["suitability"])
        st.write("**Matched skills:**", ", ".join(result["matched_skills"]) or "None detected")
        st.write("**Missing listed skills:**", ", ".join(result["missing_listed_skills"]) or "None detected")
        st.write("**Experience:**", result["experience_assessment"])
        st.write("**Qualification:**", result["qualification_assessment"])
        st.info(result["prediction_explanation"])
        st.json(result)
    except Exception as exc:
        st.error(str(exc))
