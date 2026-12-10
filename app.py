import json
from pathlib import Path
import pandas as pd
import streamlit as st
from src.dataset_loader import TEXT_NAMES, find_column, load_dataset, read_csv
from src.feature_engineering import linguistic_features
from src.predict import load_model, predict

ROOT = Path(__file__).parent
DATA = ROOT / "data/raw/fake_reviews.csv"
if not DATA.exists():
    DATA = ROOT / "data/sample_reviews.csv"

st.set_page_config("ReviewShield AI", "🛡️", layout="wide")
st.markdown("""<style>
div[data-testid="stMetric"]{border:1px solid #2563eb55;border-top:4px solid #2563eb;border-radius:12px;padding:14px}
.hero{background:linear-gradient(120deg,#0b1f4b,#2563eb);color:#fff;padding:20px 26px;border-radius:14px;margin-bottom:18px}
</style>""", unsafe_allow_html=True)

model_cache = st.cache_resource(load_model)
dataset_cache = st.cache_data(load_dataset)
history = st.session_state.setdefault("history", [])

def need_model():
    try:
        return model_cache()
    except Exception as e:
        st.error(f"{e} If the model exists, retrain it with your installed scikit-learn version.")
        st.stop()

def meta():
    path = ROOT / "models/metadata.json"
    if not path.exists():
        st.error("No evaluation results yet. Run train_model.bat."); st.stop()
    return json.loads(path.read_text())

def scores(m):
    cols = ["cv_f1", "accuracy", "precision", "recall", "f1", "roc_auc"]
    return pd.DataFrame(m["results"]).T[cols].astype(float).round(4)

def dashboard():
    df = pd.DataFrame(history, columns=["prediction", "confidence"]).dropna()
    c = st.columns(4)
    c[0].metric("Reviews analyzed", len(df))
    c[1].metric("Likely genuine", int((df.prediction == "Likely genuine").sum()))
    c[2].metric("Fake / suspicious", int((df.prediction != "Likely genuine").sum()))
    c[3].metric("Average confidence", f"{df.confidence.mean():.1%}" if len(df) else "–")
    if len(df):
        st.bar_chart(df.prediction.value_counts())
    else:
        st.info("Analyze some reviews to fill this dashboard (counts reset each session).")
    st.subheader("Model performance (test set)")
    st.dataframe(scores(meta()), width="stretch")

def single():
    text = st.text_area("Paste a product review (English)", height=150)
    if st.button("Analyze", type="primary"):
        if not text.strip():
            st.warning("Please enter a review."); return
        with st.spinner("Analyzing..."):
            r = predict([text], need_model())[0]
        history.append(r)
        show = {"Likely genuine": st.success, "Likely fake": st.error}.get(r["prediction"], st.warning)
        show(f"**Model prediction: {r['prediction']}** · confidence {r['confidence']:.1%}")
        st.progress(r["fake_probability"], f"Estimated fake probability: {r['fake_probability']:.1%}")
        st.subheader("Heuristic warning indicators")
        st.write(r["warnings"] or "No rule-based warnings.")
        st.subheader("Linguistic analysis")
        st.dataframe(pd.DataFrame([linguistic_features(text)]).round(3), hide_index=True)
        st.caption("A prediction or warning is not proof that a review is fake. Do not accuse anyone on this basis.")

def bulk():
    file = st.file_uploader("Upload a CSV", type="csv")
    if not file:
        return
    try:
        df = read_csv(file)
    except ValueError as e:
        st.error(str(e)); return
    guess = find_column(df, TEXT_NAMES)
    col = st.selectbox("Review text column", df.columns, index=list(df.columns).index(guess) if guess else 0)
    key = (file.file_id, col)
    if st.button("Analyze all", type="primary"):
        with st.spinner(f"Analyzing {len(df):,} reviews..."):
            results = predict(df[col].tolist(), need_model())
        history.extend(results)
        st.session_state.bulk = (key, df.drop(columns=list(results[0]), errors="ignore").join(pd.DataFrame(results)))
    if st.session_state.get("bulk", (None,))[0] == key:
        out = st.session_state.bulk[1]
        kinds = sorted(out.prediction.unique())
        view = out[out.prediction.isin(st.multiselect("Filter", kinds, default=kinds))]
        st.dataframe(view, width="stretch")
        # Stop spreadsheet apps from running cell text as formulas.
        safe = view.map(lambda v: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v)
        st.download_button("Download CSV", safe.to_csv(index=False).encode("utf-8-sig"), "analyzed_reviews.csv", "text/csv")

def performance():
    m = meta()
    st.info(f"Best model: **{m['best_model']}** (selected by cross-validation F1). Test reviews: {m['test_size']:,}")
    st.dataframe(scores(m), width="stretch")
    st.bar_chart(scores(m), stack=False)
    for tab, (name, r) in zip(st.tabs(list(m["results"])), m["results"].items()):
        with tab:
            st.write("Confusion matrix")
            st.dataframe(pd.DataFrame(r["confusion_matrix"], ["actual genuine", "actual fake"],
                                      ["predicted genuine", "predicted fake"]))
            st.code(r["report"])

def explorer():
    st.caption(f"File: {DATA.name}" + (" (DEMONSTRATION DATA)" if "sample" in DATA.name else ""))
    raw = pd.read_csv(DATA)
    _, rep = dataset_cache(DATA)
    c = st.columns(4)
    for col, (label, key) in zip(c, [("Rows", "rows"), ("Usable", "usable"), ("Missing", "missing"), ("Duplicates", "duplicates")]):
        col.metric(label, f"{rep[key]:,}")
    st.dataframe(raw.head(50), width="stretch")
    st.subheader("Class distribution")
    st.bar_chart(pd.Series({"genuine": rep["genuine"], "fake": rep["fake"]}))
    if "category" in raw:
        st.subheader("Reviews per category")
        st.bar_chart(raw.category.value_counts())

def about():
    st.markdown("""**ReviewShield AI** estimates whether a product review looks deceptive.

**Workflow:** CSV → cleaning and lemmatization → TF-IDF (1–2 grams) + style features → Logistic Regression, Random Forest, Linear SVM → cross-validation → test evaluation.

**Technologies:** Python, scikit-learn, NLTK, pandas, NumPy, SciPy, Matplotlib, Seaborn, Streamlit, Joblib.

**Limitations:** the fake class in the bundled dataset is *computer-generated* text, so human-written paid reviews may not be detected. English only. High test scores do not show real-world accuracy. Use results as a hint for manual checking.""")

pages = {"Dashboard": dashboard, "Review Analyzer": single, "Bulk Analysis": bulk,
         "Model Performance": performance, "Dataset Explorer": explorer, "About": about}
st.sidebar.title("🛡️ ReviewShield AI")
choice = st.sidebar.radio("Navigation", list(pages))
st.markdown(f'<div class="hero"><h2 style="color:#fff;margin:0">{choice}</h2>Detect Deceptive Reviews. Build Consumer Trust.</div>', unsafe_allow_html=True)
pages[choice]()
