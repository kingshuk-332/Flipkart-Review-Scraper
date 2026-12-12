@echo off
REM Flipkart Review API - Windows Batch Launcher
setlocal

pushd "%~dp0" || exit /b 1

REM Prefer project virtualenv if already bootstrapped (quoted for paths with spaces)
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul
    if not errorlevel 1 goto :run_venv
)

REM Check for working Python 3.9+ (skipping broken WindowsApps Store stubs)
py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul
if not errorlevel 1 goto :run_py

python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul
if not errorlevel 1 goto :run_python

python3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul
if not errorlevel 1 goto :run_python3

echo [-] Error: Python 3.9+ is not installed or not in PATH. 1>&2
echo     Please install Python 3.9+ from https://www.python.org/ 1>&2
echo     Ensure you check the box "Add Python to PATH" during installation. 1>&2
set "EXIT_CODE=1"
goto :finish

:run_venv
"%~dp0.venv\Scripts\python.exe" "%~dp0run.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
goto :finish

:run_py
py -3 "%~dp0run.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
goto :finish

:run_python
python "%~dp0run.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
goto :finish

:run_python3
python3 "%~dp0run.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
goto :finish

:finish
popd
endlocal & exit /b %EXIT_CODE%
