@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :run

echo [1/2] Creating virtual environment in .venv
py -3.11 -m venv ".venv" 2>nul
if errorlevel 1 (
    python -m venv ".venv"
)
if errorlevel 1 (
    echo ERROR: Could not find Python 3.11 or newer.
    echo Please install 64-bit Python from python.org and check "Add python.exe to PATH".
    pause
    exit /b 1
)

echo [2/2] Installing dependencies - no CUDA required
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :fail
".venv\Scripts\python.exe" -m pip install -r "requirements.txt"
if errorlevel 1 goto :fail

:run
echo Launching Maareches Kovetz Haaros
".venv\Scripts\python.exe" "main.py"
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
echo App exited with an error. Check the messages above.
pause
exit /b 1
