@echo off
rem ---------------------------------------------------------------------------
rem Runs the WHOLE pipeline on FAKE synthetic data, then opens the Streamlit app.
rem Nothing real is touched: it uses data_synthetic\, results_synthetic\ and
rem checkpoints_synthetic\. The accuracy it prints means nothing about sign language.
rem
rem Usage (Command Prompt, from anywhere):   run_synthetic_demo.bat
rem ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"

set "WLASL_DATA_DIR=data_synthetic"
set "WLASL_RESULTS_DIR=results_synthetic"
set "WLASL_CHECKPOINT_DIR=checkpoints_synthetic"
set "STREAMLIT_THEME_PRIMARY_COLOR=#7C3AED"

rem Use the project's .venv automatically if it exists (no need to activate it first).
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

echo Python in use:
"%PY%" --version
"%PY%" -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)"
if errorlevel 1 (
  echo.
  echo WARNING: this Python is outside 3.10-3.12, so requirements.txt cannot install on it.
  echo          Create an environment with:   py -3.12 -m venv .venv
  echo          ^(this script then uses it automatically^), then:
  echo          .venv\Scripts\python.exe -m pip install -r requirements.txt
)
echo.

"%PY%" -c "import numpy, pandas, torch, sklearn, matplotlib, joblib, tqdm, cv2, av, streamlit, streamlit_webrtc" >nul 2>&1
if errorlevel 1 (
  echo Some required packages are missing in THIS Python. Find which one with:
  echo     "%PY%" -c "import numpy, pandas, torch, sklearn, matplotlib, joblib, tqdm, cv2, av, streamlit, streamlit_webrtc"
  echo Then install them with:
  echo     "%PY%" -m pip install -r requirements.txt
  echo If pip stops at mediapipe, you are on Python 3.13 or newer. See the README ^(Python 3.12 needed^).
  exit /b 1
)

echo [1/4] Generating synthetic data...
"%PY%" tests\synthetic_data.py || goto :fail
echo.
echo [2/4] Training ^(about 1-3 minutes on a laptop CPU^)...
"%PY%" src\train.py --epochs 40 --patience 10 || goto :fail
echo.
echo [3/4] Evaluating on the synthetic test split...
"%PY%" src\evaluate.py || goto :fail
echo.
echo [4/4] Starting the app. Open the Local URL it prints ^(usually http://localhost:8501^).
echo       Press Ctrl+C in this window to stop it.
"%PY%" -m streamlit run app\streamlit_app.py || goto :fail
goto :eof

:fail
echo.
echo Something failed - read the message above.
exit /b 1
