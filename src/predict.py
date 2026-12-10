"""Load the saved model and predict."""
from pathlib import Path
import joblib
import numpy as np
from .feature_engineering import warnings_for

MODELS = Path(__file__).resolve().parents[1] / "models"

def load_model(folder=MODELS):
    try:
        return joblib.load(folder / "vectorizer.joblib"), joblib.load(folder / "model.joblib")
    except FileNotFoundError as e:
        raise FileNotFoundError("Model not found. Run train_model.bat first.") from e

def predict(texts, model):
    """One dict per text; empty text gets 'No text'. Confidence is None when not predicted."""
    features, clf = model
    texts = [t.strip() if isinstance(t, str) else "" for t in texts]
    out = [{"prediction": "No text", "confidence": None, "fake_probability": None,
            "warnings": ""} for _ in texts]
    idx = [i for i, t in enumerate(texts) if t]
    if idx:
        probs = clf.predict_proba(features.transform([texts[i] for i in idx]))[:, 1]
        for i, p in zip(idx, probs):
            conf = float(max(p, 1 - p))
            label = "Suspicious (uncertain)" if conf < 0.65 else "Likely fake" if p >= 0.5 else "Likely genuine"
            out[i] = {"prediction": label, "confidence": conf, "fake_probability": float(p),
                      "warnings": "; ".join(warnings_for(texts[i]))}
    return out
