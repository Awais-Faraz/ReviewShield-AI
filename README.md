# ReviewShield AI – Intelligent Fake Product Review Detection System
*Detect Deceptive Reviews. Build Consumer Trust.*

## Features
Dashboard, single and bulk review analysis with CSV export, model comparison, dataset explorer, heuristic warnings shown separately from the model prediction.

**Stack:** Python 3.11/3.12, scikit-learn, NLTK, pandas, NumPy, SciPy, Matplotlib, Seaborn, Streamlit, Joblib.

## Architecture
`app.py` (UI, 6 pages) · `src/` (loader, preprocessing, features, train, predict, evaluation) · `models/` · `data/` · `reports/evaluation/` · `tests/`

## Install and run (Windows PowerShell)
```powershell
cd ReviewShield-AI
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m src.train          # optional: a trained model is included
.\.venv\Scripts\python -m streamlit run app.py
.\.venv\Scripts\python -m pytest -q
```
Or double-click `run.bat` / `train_model.bat`. First setup needs internet (packages and NLTK WordNet).

## Dataset
Fake Reviews Dataset (Salminen et al.), about 40k Amazon-category reviews. `OR` = original human review, `CG` = computer-generated fake. Original source: https://osf.io/tyue9/ ; this copy came from the GitHub repository SayamAlt/Fake-Reviews-Detection. Check the source's terms and cite the authors before redistributing.

Own data: `python -m src.train --data path\file.csv`, with a text column (`text`, `text_`, `review`...) and a label column (`label`, `class`...). Labels: CG/fake/deceptive/1 = fake; OR/genuine/truthful/real/0 = genuine. `data/sample_reviews.csv` is demonstration data only, too small to train on.

## Evaluation (test set: 8,082 reviews)
Stratified 80/20 split; 3-fold CV on the training set with TF-IDF fitted inside each fold; best model chosen by CV F1.

| Model | CV F1 | Test F1 |
|---|---|---|
| Logistic Regression | 0.946 | 0.952 |
| Random Forest | 0.901 | 0.909 |
| **Linear SVM (selected)** | 0.950 | 0.954 |

Full metrics are in `models/metadata.json`; graphs are in `reports/evaluation/`. Predictions under 65% confidence are labelled "uncertain" (a chosen threshold).

## Screenshots
Add your own screenshots here.

## Limitations
Detects patterns of *computer-generated* text in this dataset, not necessarily paid human-written reviews. Newer AI text may differ. English only. Not production-ready; never treat a result as proof.

## Future improvements
Human-written deceptive review data, testing across product categories, probability calibration analysis, transformer models.
