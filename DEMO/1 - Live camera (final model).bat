@echo off
cd /d "%~dp0.."
.venv\Scripts\python.exe scripts\detect.py --camera 0
pause
