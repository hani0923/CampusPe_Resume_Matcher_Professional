# Resume–Job Fit Analyzer (CampusPe AI/ML Internship Assignment)

**Status:** Improved, reproducible project scaffold. Run it, inspect the generated evidence, and personalize the report before submission. This is not a guarantee of selection.

## What it does
- Accepts resume text or a PDF plus a job description.
- Returns a 0–100 model score, suitability label, matched/missing listed skills, experience/qualification notes, and a JSON-serializable result.
- Generates a reproducible synthetic practice dataset, analyzes it, compares three ML models, and records test-set errors.
- Includes a Streamlit UI, tests, and a report checklist.

## Important validity note
The bundled data is synthetic and its labels are rule-generated. It supports reproducible engineering practice but **cannot establish real-world hiring accuracy**. Do not claim the results validate hiring decisions. Clearly disclose this limitation and ask for human review. Never use this prototype as the sole basis for hiring.

## Windows setup
1. Install Python 3.10+ from https://www.python.org/downloads/ (check **Add Python to PATH**).
2. Extract this ZIP and open the folder in VS Code.
3. In VS Code: Terminal → New Terminal, then run:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/run_pipeline.py
streamlit run app.py
```

If `python` is not recognized, try `py` instead. On macOS/Linux, activate with `source .venv/bin/activate`.

## App
Open the local Streamlit URL shown in the terminal. Paste resume text or upload a PDF, paste a job description, then click **Analyze match**.

## Reproduce the analysis
`python src/run_pipeline.py` creates/refreshes the synthetic dataset, performs exploratory analysis, compares Logistic Regression, Linear SVM, and Random Forest on a held-out test set, saves the selected pipeline, writes metrics and error cases, and produces CSV outputs under `reports/`.

## Example run results (synthetic test split only)

The included run used 900 generated pairs and a stratified 80/20 split (180 test examples). Results:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority baseline | 0.7222 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression | 0.6444 | 0.3939 | 0.5200 | 0.4483 |
| Linear SVM | 0.6389 | 0.3729 | 0.4400 | 0.4037 |
| Random Forest | 0.7333 | 0.5357 | 0.3000 | 0.3846 |

Logistic Regression was selected by positive-class F1 among the three ML models. Random Forest has higher accuracy but lower recall/F1; the majority baseline also demonstrates why accuracy alone is inadequate. These are synthetic-data results, not real-world validity claims.

## Required work before submission
- Run the full pipeline and confirm it completes.
- Review generated `reports/eda_findings.md`, `reports/model_comparison.csv`, and `reports/error_analysis.csv`.
- Add at least five actual findings with the numbers from your run; do not copy example claims or invent metrics.
- Manually inspect at least five errors and explain what caused them.
- Complete `reports/critical_thinking.md` in your own words, using your measured evidence.
- Test several inputs, including empty text, unfamiliar terms, and a PDF.
- Be able to explain every function and why the split/metrics were chosen.

## GitHub submission
1. Create a repository named `resume-job-fit-analyzer`.
2. Upload the **project folder contents**, not the ZIP itself.
3. Keep the dataset, scripts, README, tests, generated reports, and AI disclosure in the repository. Do not upload `.venv/` or secrets.
4. Open the repository and check files render correctly.
5. Paste the repository URL into the assignment's Submit Assignment link before the deadline stated in your email.
6. Keep a copy of the submitted commit and prepare to explain/debug it live.

## Assignment coverage
This project is designed to cover the requested Python ML pipeline, three model comparisons, a basic UI, PDF/text input, a callable `predict(resume, job_description)` function, metrics beyond accuracy, error analysis, limitations, reproducibility, and AI-use disclosure. Confirm the outputs yourself before claiming completion.

## AI use disclosure
AI assistance was used to draft and organize project code and documentation. The candidate must review, run, test, understand, and independently validate all submitted work and disclose this assistance as required.
