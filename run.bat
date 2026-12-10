@echo off
cd /d "%~dp0"
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
pip install -q -r requirements.txt || goto :end
if not exist models\model.joblib python -m src.train
streamlit run app.py
:end
pause
