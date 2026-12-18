@echo off
rem Запуск окна транскриптора без консоли. Если окно не появляется — run_debug.bat покажет ошибку.
cd /d "%~dp0"
set PYTHONWARNINGS=ignore
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
start "" "%~dp0venv\Scripts\pythonw.exe" "%~dp0gui.py"
