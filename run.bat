@echo off
REM Vision Safety Analysis - Quick Run Script
REM This script sets up the environment and runs the pipeline

echo.
echo ╔════════════════════════════════════════════════════════════╗
echo ║      Vision Safety Analysis - Pipeline Launcher            ║
echo ╚════════════════════════════════════════════════════════════╝
echo.

REM Check if .env file exists
if not exist ".env" (
    echo ❌ ERROR: .env file not found!
    echo.
    echo Please create .env file:
    echo   1. Copy: copy .env.template .env
    echo   2. Edit: Open .env and add your Hugging Face token
    echo   3. Save and try again
    echo.
    echo See SETUP.md for detailed instructions.
    pause
    exit /b 1
)

echo ✅ .env file found
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ ERROR: Python not found!
    echo.
    echo Please install Python from https://www.python.org/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

echo ✅ Python found
echo.

REM Check if requirements are installed
python -c "import dotenv" >nul 2>&1
if errorlevel 1 (
    echo ℹ️ Installing required packages...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo ❌ Failed to install requirements
        pause
        exit /b 1
    )
    echo.
)

echo ✅ Dependencies ready
echo.

REM Run the main pipeline
echo 🚀 Starting pipeline...
echo.

python main_pipeline.py

if errorlevel 1 (
    echo.
    echo ❌ Pipeline encountered an error.
    pause
    exit /b 1
)

echo.
echo ✅ Pipeline completed successfully!
pause
