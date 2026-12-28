@echo off
title HAR Studio - Human Activity Recognition
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m gui.app
) else (
    python -m gui.app
)
if errorlevel 1 (
    echo.
    echo HAR Studio could not start. Check that the Python environment is installed.
    pause
)
