"""Metrics and graphs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

def evaluate(model, X, y):
    pred, proba = model.predict(X), model.predict_proba(X)[:, 1]
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba),
            "confusion_matrix": confusion_matrix(y, pred).tolist(),
            "report": classification_report(y, pred, target_names=["genuine", "fake"])}

def save_graphs(results, folder):
    table = pd.DataFrame(results).T[["accuracy", "precision", "recall", "f1", "roc_auc"]].astype(float)
    table.plot.bar(figsize=(9, 4), rot=0, ylim=(0, 1), title="Test-set comparison")
    plt.legend(loc="lower right"); plt.tight_layout(); plt.savefig(folder / "comparison.png", dpi=130); plt.close()
    for name, r in results.items():
        plt.figure(figsize=(4, 3.2))
        sns.heatmap(r["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["genuine", "fake"], yticklabels=["genuine", "fake"])
        plt.title(name); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout()
        plt.savefig(folder / f"cm_{name.replace(' ', '_')}.png", dpi=130); plt.close()
