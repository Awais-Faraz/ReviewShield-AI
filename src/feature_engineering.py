"""Linguistic features and heuristic warnings."""
import re
from collections import Counter
import numpy as np

PROMO = ["must buy", "best ever", "highly recommend", "amazing", "perfect", "awesome",
         "buy now", "100%", "love it", "life changing", "best product"]

def linguistic_features(text):
    text = text if isinstance(text, str) else ""
    words = re.findall(r"[A-Za-z']+", text)
    n = max(len(words), 1)
    counts = Counter(w.lower() for w in words if len(w) > 3)
    low = text.lower()
    return {
        "review_length": len(text),
        "word_count": len(words),
        "avg_word_length": sum(map(len, words)) / n,
        "exclamation_rate": text.count("!") / n,
        "capital_ratio": sum(c.isupper() for c in text) / max(sum(c.isalpha() for c in text), 1),
        "repeated_word_ratio": sum(c - 1 for c in counts.values()) / n,
        "promo_phrases": sum(low.count(p) for p in PROMO),
        "sentence_count": len([s for s in re.split(r"[.!?]+", text) if s.strip()]),
    }

def feature_matrix(texts):
    return np.array([list(linguistic_features(t).values()) for t in texts], dtype=float)

def warnings_for(text):
    """Rule-based hints only. They do not change the model's prediction."""
    f = linguistic_features(text)
    checks = [
        (f["promo_phrases"] >= 2, "Heavy promotional wording"),
        (f["repeated_word_ratio"] > 0.15, "Many repeated words"),
        (f["capital_ratio"] > 0.3, "Unusual capitalization"),
        (f["exclamation_rate"] > 0.15, "Frequent exclamation marks"),
        (f["word_count"] < 8, "Very short or generic text (prediction is less reliable)"),
    ]
    return [message for hit, message in checks if hit]
