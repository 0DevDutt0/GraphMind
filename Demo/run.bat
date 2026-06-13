@echo off
cd /d "%~dp0\.."
call venv\Scripts\activate.bat
pip install -q -r Demo\requirements.txt
streamlit run Demo\app.py
