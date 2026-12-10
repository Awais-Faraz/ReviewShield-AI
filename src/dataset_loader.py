"""Flexible CSV loading and label normalisation."""
import pandas as pd

TEXT_NAMES = ["text_", "text", "review", "review_text", "reviewtext", "content", "body"]
LABEL_NAMES = ["label", "class", "deceptive", "is_fake", "target"]
LABELS = {"cg": 1, "fake": 1, "deceptive": 1, "1": 1, "or": 0, "genuine": 0,
          "truthful": 0, "real": 0, "0": 0}  # numeric: 1 = fake, 0 = genuine

def read_csv(source):
    try:
        df = pd.read_csv(source)
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source, encoding="latin-1")
    except Exception as e:
        raise ValueError(f"Could not read this CSV: {e}") from e
    if df.empty:
        raise ValueError("The CSV has no rows.")
    return df

def find_column(df, names):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    return next((lookup[n] for n in names if n in lookup), None)

def load_dataset(source, text_col=None, label_col=None):
    """Return (clean DataFrame[text, label], report dict)."""
    df = read_csv(source)
    text_col = text_col or find_column(df, TEXT_NAMES)
    label_col = label_col or find_column(df, LABEL_NAMES)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"Text/label columns not found. Columns: {list(df.columns)}")
    out = pd.DataFrame({"text": df[text_col], "label": df[label_col]})
    missing = int((out.text.isna() | out.label.isna()).sum())
    out = out.dropna()
    out["label"] = out.label.astype(str).str.strip().str.lower().str.replace(r"\.0$", "", regex=True).map(LABELS)
    unknown = int(out.label.isna().sum())
    out = out.dropna()
    out["text"] = out.text.astype(str).str.strip()
    out = out[out.text != ""]
    before = len(out)
    out = out.drop_duplicates("text").reset_index(drop=True)
    out["label"] = out.label.astype(int)
    report = {"rows": len(df), "missing": missing, "unknown_labels": unknown,
              "duplicates": before - len(out), "usable": len(out),
              "genuine": int((out.label == 0).sum()), "fake": int((out.label == 1).sum())}
    return out, report
