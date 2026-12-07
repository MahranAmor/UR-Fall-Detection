@echo off
rem One-time setup for the demo: Python env + packages + MediaPipe pose model.
rem Needs Python 3.10 to 3.12 (python.org) and internet. No dataset needed.
cd /d "%~dp0.."

if exist .venv\Scripts\python.exe goto :packages
echo Creating the Python environment (.venv)...
set "PY="
for %%V in (3.12 3.11 3.10) do (
  if not defined PY py -%%V -c "1" >nul 2>&1 && set "PY=py -%%V"
)
if not defined PY set "PY=python"
%PY% -m venv .venv
if errorlevel 1 (
  echo.
  echo Could not create the environment. Install Python 3.12 from python.org
  echo ^(tick "Add python.exe to PATH"^) and run this file again.
  pause & exit /b 1
)

:packages
echo Installing packages (first time: a few minutes)...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 ( echo. & echo PyTorch install failed, check the internet and run this file again. & pause & exit /b 1 )
.venv\Scripts\python.exe -m pip install opencv-python mediapipe==1.2.2 numpy pandas matplotlib
if errorlevel 1 ( echo. & echo Package install failed, see the message above. & pause & exit /b 1 )

if not exist models\pose_landmarker_full.task (
  echo Downloading the MediaPipe pose model...
  curl -L -o models\pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
)

echo.
echo Setup done. Now run launchers 1 to 4.
pause
