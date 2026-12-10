@echo off
rem Double-click: annotates every new video in input_videos\ into outputs\<name>\annotated.mp4
cd /d "%~dp0"
".venv\Scripts\python.exe" app.py %*
echo.
echo Finished. Results are in the outputs folder.
pause
