@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "CHECK=import sys; sys.exit(sys.version_info < (3, 10))"
set "PY=py -3"
%PY% -c "%CHECK%" >nul 2>nul && goto run
set "PY=python"
%PY% -c "%CHECK%" >nul 2>nul && goto run
echo Не найден Python 3.10 или новее.
echo Установите его с https://www.python.org/downloads/ и запустите этот файл ещё раз.
pause
exit /b 1
:run
%PY% setup.py
pause
