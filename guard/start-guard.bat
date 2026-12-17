@echo off
rem verbatim-guard restart loop: relaunches the guard 5 s after any exit.
rem The venv is created by scripts\install-guard.ps1.
set "VENV=%~dp0.venv\Scripts\python.exe"
if not exist "%VENV%" (
    echo [start-guard] venv python not found: %VENV%
    echo [start-guard] run scripts\install-guard.ps1 first
    pause
    exit /b 1
)
if not exist "%~dp0logs" mkdir "%~dp0logs"
:loop
"%VENV%" "%~dp0guard.py" >> "%~dp0logs\guard-out.log" 2>&1
echo [start-guard] guard exited, restarting in 5 s
timeout /t 5 /nobreak >nul
goto loop
