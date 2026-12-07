@echo off
cd /d "%~dp0.."
.venv\Scripts\python.exe scripts\live_combo.py --video results\demo\fall-03.mp4
pause
