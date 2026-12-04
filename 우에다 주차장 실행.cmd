@echo off
setlocal
cd /d "%~dp0"
set "parking_python=python"
where python >nul 2>nul
if errorlevel 1 set "parking_python=py -3"
%parking_python% -m src.web.live_server --open
if errorlevel 1 pause
