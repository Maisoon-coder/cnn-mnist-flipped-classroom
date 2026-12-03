@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo ============================================================
echo   500-image handwritten test set  -  FC vs CNN accuracy
echo ============================================================
echo.
"%~dp0.venv\Scripts\python.exe" "scripts\demo_testset.py"
echo.
pause
