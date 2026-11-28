"""Run dataset generation, EDA, three-model comparison, and error analysis."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
from data import make_dataset

DATA = ROOT / "data" / "synthetic_pairs.csv"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

def main():
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = make_dataset()
    df.to_csv(DATA, index=False)
    df["combined_text"] = df["resume"] + " [JOB] " + df["job_description"]
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        df["combined_text"], df["label"], df.index, test_size=.2, random_state=42, stratify=df["label"]
    )
    candidates = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1200, class_weight="balanced"),
        "Linear SVM": LinearSVC(class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1),
    }
    results, fitted = [], {}
    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=15000, sublinear_tf=True)),
            ("model", estimator)
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        row = {
            "model": name,
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred, zero_division=0), 4),
            "recall": round(recall_score(y_test, pred, zero_division=0), 4),
            "f1": round(f1_score(y_test, pred, zero_division=0), 4),
        }
        results.append(row)
        fitted[name] = (pipe, pred)
        print(name, row)
    result_df = pd.DataFrame(results).sort_values(["f1", "recall"], ascending=False)
    ml_results = result_df[result_df["model"] != "Majority baseline"]
    best_name = ml_results.iloc[0]["model"]
    best_pipe, best_pred = fitted[best_name]
    joblib.dump(best_pipe, MODELS / "selected_pipeline.joblib")
    result_df.to_csv(REPORTS / "model_comparison.csv", index=False)
    test_rows = df.loc[idx_test].copy()
    test_rows["actual_label"] = y_test.values
    test_rows["predicted_label"] = best_pred
    errors = test_rows[test_rows.actual_label != test_rows.predicted_label].copy()
    errors[["pair_id","role","skill_overlap","experience_years","required_experience","actual_label","predicted_label","resume","job_description"]].head(30).to_csv(REPORTS / "error_analysis.csv", index=False)
    # Generate visual evidence for EDA findings.
    plt.figure(figsize=(6, 4))
    df["label"].value_counts().sort_index().plot(kind="bar")
    plt.title("Synthetic label distribution")
    plt.xlabel("Label (0 = review, 1 = positive)")
    plt.ylabel("Number of pairs")
    plt.tight_layout()
    plt.savefig(REPORTS / "eda_class_balance.png", dpi=150)
    plt.close()

    overlap_rates = df.groupby(pd.cut(df.skill_overlap, bins=[-0.01, .25, .50, .65, .80, 1.01], labels=["≤0.25", ".26–.50", ".51–.65", ".66–.80", ".81–1.00"], include_lowest=True))["label"].mean()
    plt.figure(figsize=(7, 4))
    overlap_rates.plot(kind="bar")
    plt.title("Positive label rate by skill-overlap band")
    plt.xlabel("Skill overlap band")
    plt.ylabel("Positive label rate")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(REPORTS / "eda_overlap_vs_label.png", dpi=150)
    plt.close()

    role_rates = df.groupby("role")["label"].mean().sort_values()
    plt.figure(figsize=(8, 4))
    role_rates.plot(kind="barh")
    plt.title("Positive label rate by synthetic role")
    plt.xlabel("Positive label rate")
    plt.tight_layout()
    plt.savefig(REPORTS / "eda_role_label_rate.png", dpi=150)
    plt.close()

    role_table = df.groupby("role").agg(examples=("label", "size"), positive_rate=("label", "mean"), mean_overlap=("skill_overlap", "mean")).round(3)
    exp_table = df.groupby("required_experience")["label"].mean().round(3)
    eda = [
        "# Generated EDA findings",
        "",
        f"- Dataset size: **{len(df)}** synthetic resume/job pairs.",
        f"- Positive label share: **{df.label.mean():.1%}**; negative share: **{1-df.label.mean():.1%}**.",
        f"- Mean skill overlap: **{df.skill_overlap.mean():.3f}**; median: **{df.skill_overlap.median():.3f}**.",
        f"- Duplicate resume/job pair count: **{df.duplicated(['resume','job_description']).sum()}**.",
        f"- Missing values in required text/label columns: **{int(df[['resume','job_description','label']].isna().sum().sum())}**.",
        f"- Mean label rate among overlap >= 0.65: **{df.loc[df.skill_overlap>=.65,'label'].mean():.1%}**.",
        f"- Mean label rate among overlap < 0.65: **{df.loc[df.skill_overlap<.65,'label'].mean():.1%}**.",
        "- Label rate by role and experience requirement is shown in the tables below.",
        "",
        "## Label rate by role",
        role_table.to_markdown(),
        "",
        "## Label rate by required experience",
        exp_table.to_frame("positive_rate").to_markdown(),
        "",
        "## Visualizations",
        "- `eda_class_balance.png`: synthetic label counts.",
        "- `eda_overlap_vs_label.png`: label rate by overlap band.",
        "- `eda_role_label_rate.png`: label rate by role.",
        "",
        "These are computed from synthetic data and rule-generated labels. Do not interpret them as real hiring findings."
    ]
    (REPORTS / "eda_findings.md").write_text("\n".join(eda), encoding="utf-8")
    (REPORTS / "evaluation.txt").write_text(
        f"Selected by held-out F1: {best_name}\n\n" +
        classification_report(y_test, best_pred, zero_division=0) +
        "\nConfusion matrix:\n" + str(confusion_matrix(y_test, best_pred)) +
        "\n\nSynthetic dataset only; metrics are not evidence of real-world validity.\n", encoding="utf-8")
    (REPORTS / "experiment_log.md").write_text(
        "# Experiment log\n\n"
        f"- Dataset: {len(df)} synthetic pairs; deterministic seed 2026.\n"
        "- Split: stratified 80/20 train/test split, random_state=42.\n"
        "- Text features: word and bigram TF-IDF, max_features=15000.\n"
        "- Compared: majority-class baseline, Logistic Regression, Linear SVM, Random Forest.\n"
        f"- Selection: highest held-out F1 among ML models selected **{best_name}**.\n"
        "- No hyperparameter tuning was performed; report these as baseline experiments.\n"
        "- Labels are generated by a synthetic rule; metrics do not validate real hiring performance.\n",
        encoding="utf-8"
    )
    print(f"Saved pipeline: {best_name}; reports written to {REPORTS}")
    print("Inspect all generated reports and errors; explain them honestly.")

if __name__ == "__main__":
    main()
