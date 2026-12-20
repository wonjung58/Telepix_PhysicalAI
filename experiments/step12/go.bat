@echo off
set OMNI_KIT_ACCEPT_EULA=YES
cd /d C:\RobotLab\isaac
call python.bat -u C:\RobotLab\step12\sim.py %1 > C:\RobotLab\step12\%1.log 2>&1
exit /b %ERRORLEVEL%
