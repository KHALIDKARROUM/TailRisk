@echo off
rem Double-click to open TailRisk in the browser. Close this window to stop it.
cd /d "%~dp0"
title TailRisk - close this window to stop
where tailrisk >nul 2>nul
if errorlevel 1 (
  echo TailRisk is not installed yet. Open a terminal in this folder and run:  pip install -e .
  pause
  exit /b 1
)
echo Starting TailRisk. Your browser opens in a few seconds.
tailrisk app
if errorlevel 1 pause
