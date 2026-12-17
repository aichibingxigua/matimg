@echo off
chcp 65001 >nul
rem ========== matimg one-click batch analysis ==========
rem Usage: double-click this file, or in cmd:  yijian.bat 0.25
rem Argument = micron per pixel (scale bar 50um over 200px -> 0.25)
rem This wrapper only calls run_all.ps1 (keep this file ASCII-only).
setlocal
set "PS=pwsh"
where pwsh >nul 2>nul || set "PS=powershell"
set "SCALE=%~1"
if "%SCALE%"=="" set "SCALE=1.0"
"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1" -Scale %SCALE%
echo.
pause
