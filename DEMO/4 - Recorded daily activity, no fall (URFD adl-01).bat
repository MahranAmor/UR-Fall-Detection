@echo off
cd /d "%~dp0.."
.venv\Scripts\python.exe scripts\live_combo.py --video DEMO\videos\adl-01.mp4
pause
