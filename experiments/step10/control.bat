@echo off
setlocal
cd /d "%~dp0.."
set "RENDER_PY=%CD%\env\Scripts\python.exe"
set "POLICY_PY=C:\conda-envs\botsort\python.exe"
set "ROBOT_PATH=%PATH%"
set OPENBLAS_NUM_THREADS=1
set OMNI_KIT_ACCEPT_EULA=YES
cd isaac
call python.bat -u "%~dp0control.py" > "%~dp0control.log" 2> "%~dp0control.err"
exit /b %ERRORLEVEL%
