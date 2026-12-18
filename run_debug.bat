@echo off
rem Запуск окна с консолью: видны ошибки и предупреждения.
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
"%~dp0venv\Scripts\python.exe" "%~dp0gui.py"
pause
