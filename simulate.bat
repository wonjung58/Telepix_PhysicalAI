@echo off
setlocal
cd /d "%~dp0"
if not defined ISAAC_ROOT set "ISAAC_ROOT=C:\isaacsim"
if not defined POLICY_PY set "POLICY_PY=%CD%\.policy\Scripts\python.exe"
if not defined RENDER_PY set "RENDER_PY=%CD%\.render\Scripts\python.exe"
set "ROBOT_PATH=%PATH%"
set OPENBLAS_NUM_THREADS=1
set "ENTRY=%CD%\main.py"
if /I "%~1"=="policy" set "ENTRY=%CD%\step85\run.py"
if not exist "%ISAAC_ROOT%\python.bat" exit /b 2
cd /d "%ISAAC_ROOT%"
call python.bat -u "%ENTRY%" %2 %3 %4
exit /b %ERRORLEVEL%
