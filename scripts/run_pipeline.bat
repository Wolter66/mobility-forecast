@echo off
rem Full pipeline run (for Windows Task Scheduler)
cd /d "%~dp0.."
".venv\Scripts\python.exe" -m src.pipeline >> data\pipeline.log 2>&1
