@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo  Building 64-bit Windows .exe - PyInstaller --onedir
echo  Target: 8 GB RAM / Intel Iris Xe 128 MB VRAM
echo ============================================================

if exist ".venv\Scripts\python.exe" goto :install_check

echo Creating virtual environment in .venv
py -3.11 -m venv ".venv" 2>nul
if errorlevel 1 (
    python -m venv ".venv"
)
if errorlevel 1 (
    echo ERROR: 64-bit Python 3.11 or newer was not found.
    echo Install it from python.org and check "Add python.exe to PATH".
    pause
    exit /b 1
)

:install_check
echo Ensuring dependencies and PyInstaller are installed
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :fail
".venv\Scripts\python.exe" -m pip install -r "requirements.txt"
if errorlevel 1 goto :fail

echo Running PyInstaller --onedir for fast startup and reliability
".venv\Scripts\pyinstaller.exe" ^
    --noconfirm ^
    --clean ^
    --onedir ^
    --windowed ^
    --name "MaarechesKovetzHaaros" ^
    --collect-submodules google.genai ^
    --collect-submodules ebooklib ^
    --hidden-import fitz ^
    --hidden-import sounddevice ^
    --hidden-import soundfile ^
    "main.py"

if errorlevel 1 goto :fail

echo.
echo ============================================================
echo  BUILD SUCCEEDED!
echo  Run: dist\MaarechesKovetzHaaros\MaarechesKovetzHaaros.exe
echo ============================================================
pause
exit /b 0

:fail
echo.
echo BUILD FAILED. Check the error messages above.
pause
exit /b 1
