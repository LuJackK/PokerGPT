@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel% equ 0 (
    py -3 play_poker.py
) else (
    python play_poker.py
)

if errorlevel 1 (
    echo.
    echo PokerGPT could not start. Install the local requirements with:
    echo     pip install -r requirements-play.txt
    pause
)
