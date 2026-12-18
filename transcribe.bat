@echo off
rem Перетащите видео/аудио на этот файл или: transcribe.bat "файл.mp4" --lang uk --speakers 4
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set PYTHONWARNINGS=ignore
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
cd /d "%~dp0"
if "%~1"=="" (
  echo Перетащите файл записи на transcribe.bat
  pause
  exit /b 1
)
"%~dp0venv\Scripts\python.exe" "%~dp0transcribe.py" %*
pause
