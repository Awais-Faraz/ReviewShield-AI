"""Train, compare and save models:  python -m src.train [--data file.csv]"""
import argparse, json
from datetime import date
from pathlib import Path
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler
from sklearn.svm import LinearSVC
from .dataset_loader import load_dataset
from .evaluation import evaluate, save_graphs
from .feature_engineering import feature_matrix
from .preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]

def build_features():
    tfidf = TfidfVectorizer(preprocessor=clean_text, token_pattern=r"[a-z']+|[!?]",
                            ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
    style = Pipeline([("raw", FunctionTransformer(feature_matrix)), ("scale", MaxAbsScaler())])
    return FeatureUnion([("tfidf", tfidf), ("style", style)])

def main(data):
    df, report = load_dataset(data)
    print("Dataset:", report)
    if min(report["genuine"], report["fake"]) < 10:
        raise SystemExit("Need at least 10 reviews of each class.")
    Xtr, Xte, ytr, yte = train_test_split(df.text, df.label, test_size=0.2,
                                          stratify=df.label, random_state=42)
    candidates = {
        "Logistic Regression": (LogisticRegression(max_iter=2000), {"clf__C": [1, 4]}),
        "Random Forest": (RandomForestClassifier(n_estimators=80, max_depth=40, n_jobs=-1, random_state=42), {}),
        "Linear SVM": (CalibratedClassifierCV(LinearSVC(), cv=3), {"clf__estimator__C": [0.3, 1]}),
    }
    fitted, results = {}, {}
    cv = StratifiedKFold(3, shuffle=True, random_state=42)
    for name, (clf, grid) in candidates.items():
        # TF-IDF sits inside the pipeline, so each CV fold fits it on its own training part.
        search = GridSearchCV(Pipeline([("features", build_features()), ("clf", clf)]),
                              grid, cv=cv, scoring="f1")
        search.fit(Xtr, ytr)
        fitted[name] = search.best_estimator_
        results[name] = {"cv_f1": search.best_score_, **evaluate(fitted[name], Xte, yte)}
        print(f"{name}: CV F1={search.best_score_:.4f}  test F1={results[name]['f1']:.4f}", flush=True)
    best = max(results, key=lambda n: results[n]["cv_f1"])  # chosen on CV, not on test data
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports/evaluation").mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best]["features"], ROOT / "models/vectorizer.joblib", compress=3)
    joblib.dump(fitted[best]["clf"], ROOT / "models/model.joblib", compress=3)
    meta = {"best_model": best, "trained": str(date.today()), "dataset": Path(data).name,
            "dataset_report": report, "test_size": len(yte), "results": results}
    (ROOT / "models/metadata.json").write_text(json.dumps(meta, indent=2))
    save_graphs(results, ROOT / "reports/evaluation")
    print("Best model:", best)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data/raw/fake_reviews.csv"))
    main(p.parse_args().data)
