@echo off
REM One-click local run for Windows. Requires Python 3.10-3.12 (install via: winget install Python.Python.3.11)
cd /d "%~dp0"
if not exist venv (
    py -3.11 -m venv venv || py -3.12 -m venv venv || py -3.10 -m venv venv || goto :nopython
    venv\Scripts\python -m pip install --upgrade pip
    venv\Scripts\python -m pip install -r requirements.txt
)
echo Starting PCOSense at http://127.0.0.1:5000
venv\Scripts\python app.py
goto :eof
:nopython
echo Python 3.10, 3.11 or 3.12 is required (TensorFlow does not support newer versions).
pause
