@echo off
rem Double-click to start fimufit. The first start installs everything (a few minutes).
title fimufit
cd /d "%~dp0"

where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% --version >nul 2>nul
if errorlevel 1 (
  echo.
  echo  Python was not found.
  echo  Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH",
  echo  or download the ready-made fimufit.exe from the Releases page on GitHub instead.
  echo.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Setting up fimufit for the first time...
  %PY% -m venv .venv || goto :fail
  ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
  ".venv\Scripts\python.exe" -m pip install . || goto :fail
)

".venv\Scripts\python.exe" -m mufit.ui %*
exit /b 0

:fail
echo.
echo  Installation failed. Delete the .venv folder and try again, or use fimufit.exe from the Releases page.
pause
exit /b 1
