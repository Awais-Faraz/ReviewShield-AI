# 🛡️ ReviewShield AI
### Intelligent Fake Product Review Detection System

**Detect Deceptive Reviews. Build Consumer Trust.**

ReviewShield AI is a Machine Learning and Natural Language Processing (NLP) based application designed to identify potentially fake, deceptive, and genuine product reviews.

The system analyzes review text using NLP preprocessing, TF-IDF feature extraction, linguistic features, and trained Machine Learning classifiers to identify suspicious review patterns.

Built with Python, Scikit-learn, NLTK, and Streamlit, ReviewShield AI provides an interactive dashboard for individual review analysis, bulk CSV processing, dataset exploration, and model performance evaluation.

---

## 🚀 Key Features

- **Single Review Detection:** Analyze individual product reviews and predict whether they are likely genuine or fake.
- **Bulk Review Analysis:** Upload CSV files and analyze multiple reviews simultaneously.
- **ML-Based Classification:** Compare Logistic Regression, Random Forest, and Linear SVM.
- **NLP Processing:** Clean, tokenize, and preprocess review text.
- **TF-IDF Feature Extraction:** Extract meaningful textual patterns using unigram and bigram features.
- **Linguistic Analysis:** Examine review length, word patterns, capitalization, punctuation, and other writing characteristics.
- **Confidence Scoring:** Display prediction confidence and estimated fake probability.
- **Suspicious Pattern Detection:** Show additional heuristic warnings separately from ML predictions.
- **Model Performance Dashboard:** Explore accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices.
- **Dataset Explorer:** Inspect dataset records, class distribution, missing values, and duplicates.
- **CSV Export:** Download analyzed review results for further examination.

## 🧠 Machine Learning Workflow

ReviewShield AI follows a complete Machine Learning pipeline:

1. Dataset Collection
2. Data Cleaning and Preparation
3. NLP Text Preprocessing
4. Linguistic Feature Engineering
5. TF-IDF Vectorization
6. Machine Learning Model Training
7. Cross-Validation and Model Comparison
8. Model Evaluation
9. Review Classification
10. Prediction and Visualization

### Models Implemented

| Algorithm | Purpose |
|---|---|
| Logistic Regression | Text classification |
| Random Forest | Ensemble classification |
| Linear SVM | High-dimensional text classification |

The best-performing model is selected using cross-validation F1-score.

## 📊 Model Performance

The included evaluation metadata reports the following results on an 8,082-review held-out test set.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 95.20% | 95.81% | 94.53% | 95.16% |
| Random Forest | 91.12% | 92.76% | 89.18% | 90.94% |
| **Linear SVM** | **95.43%** | **95.76%** | **95.07%** | **95.42%** |

**Selected Model: Linear SVM**

The Linear SVM achieved the highest cross-validation F1-score and was selected as the final model.

<sub>These results represent evaluation on the included dataset, not guaranteed real-world performance on every e-commerce platform.</sub>

## 🗂️ Project Structure

```text
ReviewShield-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── run.bat
├── train_model.bat
├── .gitignore
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── sample_reviews.csv
│
├── models/
│   ├── model.joblib
│   ├── vectorizer.joblib
│   └── metadata.json
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── dataset_loader.py
│   ├── train.py
│   ├── predict.py
│   └── evaluation.py
│
├── tests/
│   ├── test_preprocessing.py
│   └── test_prediction.py
│
└── reports/
    └── evaluation/
```

## 🛠️ Technology Stack

| Technology | Usage |
|---|---|
| Python | Core programming language |
| Scikit-learn | Machine Learning algorithms |
| NLTK | Natural Language Processing |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| SciPy | Scientific computing |
| TF-IDF | Text feature extraction |
| Streamlit | Interactive web application |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Model serialization |
| Pytest | Automated testing |

## 📦 Installation and Setup

### Prerequisites

- Python 3.11 or 3.12
- Git
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/Awais-Faraz/ReviewShield-AI.git
```

### 2. Navigate to Project Directory

```bash
cd ReviewShield-AI
```

### 3. Create Virtual Environment

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
```

### 4. Activate Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again.

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Run the Application

```bash
python -m streamlit run app.py
```

Open your browser:

```text
http://localhost:8501
```

## 🏋️ Model Training

A pre-trained model is included in the repository.

To train the models again using your own labeled dataset:

```bash
python -m src.train --data data/raw/fake_reviews.csv
```

The training pipeline compares the implemented classifiers, evaluates their performance, and saves the selected model and vectorizer.

**Note:** A suitable labeled dataset must be placed at the specified path before running training.

## 📁 Dataset Information

This project uses the Fake Reviews Dataset associated with Salminen et al., containing approximately 40,000 Amazon-category reviews.

Dataset source:

https://osf.io/tyue9/

The dataset uses:

- `OR`: Original human-written reviews.
- `CG`: Computer-generated reviews.

### Dataset Statistics

| Metric | Value |
|---|---:|
| Total records | 40,432 |
| Duplicate reviews removed | 22 |
| Usable records | 40,410 |
| Genuine reviews | 20,215 |
| Fake reviews | 20,195 |
| Test records | 8,082 |

The included `data/sample_reviews.csv` is demonstration data and should not be treated as a substitute for the full labeled training dataset.

Please check the original dataset's licensing and attribution requirements before redistribution.

## 🧪 Testing

Run automated tests using:

```bash
python -m pytest -v
```

The tests cover review preprocessing and prediction functionality.

## 📈 Application Modules

### 1. Dashboard
View review analysis statistics and model performance.

### 2. Review Analyzer
Submit individual product reviews and receive ML predictions with confidence scores and linguistic indicators.

### 3. Bulk Analysis
Upload CSV files, analyze multiple reviews, filter results, and export predictions.

### 4. Model Performance
Compare classification algorithms and inspect confusion matrices and evaluation metrics.

### 5. Dataset Explorer
Explore dataset records, class distribution, missing values, and duplicate statistics.

### 6. About
Learn about the project architecture, technology stack, workflow, and limitations.

## 🔍 Responsible AI and Limitations

ReviewShield AI is an experimental review classification system.

Important limitations:

- The included dataset distinguishes original human-written reviews from computer-generated reviews.
- Paid or deceptive reviews written by humans may not be detected reliably.
- The current training data is English-language and domain-specific.
- Newer AI-generated writing styles may differ from the training data.
- Confidence scores should not be interpreted as guaranteed probabilities of real-world deception.
- A suspicious prediction is not proof that a reviewer or seller is dishonest.

The application is intended to support review analysis and human moderation, not automatically accuse users or permanently block reviews.

## 🔮 Future Improvements

- Browser extension for real-time review analysis.
- E-commerce platform integrations.
- Amazon and Daraz review analysis.
- Multilingual review detection.
- Transformer-based NLP models.
- Improved detection of human-written deceptive reviews.
- Reviewer behavior and temporal pattern analysis.
- Human moderation and feedback system.
- Model retraining with newly labeled datasets.

## 👨‍💻 Developer

**Awais Faraz**

AI Student | Python | Machine Learning | NLP | Artificial Intelligence

GitHub: https://github.com/Awais-Faraz

## ⭐ Support

If you find this project useful, consider giving the repository a star ⭐ on GitHub.

Your feedback and contributions are welcome!

---

**ReviewShield AI — Making Online Reviews More Trustworthy Through Artificial Intelligence.**
