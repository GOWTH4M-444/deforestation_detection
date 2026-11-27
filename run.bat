@echo off
REM One command for Windows: run.bat
cd /d "%~dp0"

if not exist .venv (
  echo ^>^> Creating virtual environment
  py -3 -m venv .venv || python -m venv .venv
  if errorlevel 1 ( echo Python 3.10+ is required. & exit /b 1 )
)
call .venv\Scripts\activate.bat

if not exist .venv\.deps-installed (
  echo ^>^> Installing dependencies ^(first run takes a few minutes^)
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt || exit /b 1
  type nul > .venv\.deps-installed
)

echo ^>^> Starting dashboard at http://localhost:8501
streamlit run app.py %*
