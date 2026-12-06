@echo off
rem The following function was generated with the help of Claude
rem MedCoFuse-VQA: double-click this file to start the app (Windows 10/11).
rem The first start installs the Python libraries it needs (internet, about 1 GB, a few minutes). Later starts are quick.
rem Exit codes are tested with "%errorlevel%"=="0": "if errorlevel 1" misses negative codes (crashes, py launcher errors).
setlocal EnableExtensions
cd /d "%~dp0"
title MedCoFuse-VQA
if not exist "launch.py" goto not_unzipped
if not exist "server.py" goto not_unzipped
if /i "%MEDVQA_USE_UV%"=="1" goto use_uv

rem 1) a Python 3.11-3.14 that is already installed (3.14 has PyTorch wheels; 3.10 does not qualify)
echo Looking for Python 3.11, 3.12, 3.13 or 3.14 ...
set "PYCMD="
call :try_python py -3.12
if not defined PYCMD call :try_python py -3.13
if not defined PYCMD call :try_python py -3.11
if not defined PYCMD call :try_python py -3.14
if not defined PYCMD call :try_python py -3
if not defined PYCMD call :try_python python
if not defined PYCMD call :try_python python3
if not defined PYCMD call :try_python "%LOCALAPPDATA%\Python\pythoncore-3.12-64\python.exe"
if not defined PYCMD call :try_python "%LOCALAPPDATA%\Python\pythoncore-3.13-64\python.exe"
if not defined PYCMD call :try_python "%LOCALAPPDATA%\Python\pythoncore-3.11-64\python.exe"
if not defined PYCMD call :try_python "%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
if not defined PYCMD call :try_python "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PYCMD call :try_python "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not defined PYCMD call :try_python "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined PYCMD call :try_python "%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
%* -c "import sys, venv, ensurepip; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 14) else 1)" >nul 2>&1
if "%errorlevel%"=="0" set "PYCMD=%*"
exit /b 0

:get_uv
echo Python 3.11-3.14 was not found. Downloading a private copy of Python (about 50 MB) into "%MEDVQA_DIR%" ...
set "UVARCH=x86_64"
if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" set "UVARCH=aarch64"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $d=Join-Path $env:MEDVQA_DIR 'uv'; New-Item -ItemType Directory -Force -Path $d | Out-Null; $z=Join-Path $env:TEMP 'medvqa-uv.zip'; Invoke-WebRequest -UseBasicParsing -Uri ('https://github.com/astral-sh/uv/releases/latest/download/uv-' + $env:UVARCH + '-pc-windows-msvc.zip') -OutFile $z; Expand-Archive -Force -Path $z -DestinationPath $d; Remove-Item $z"
if exist "%MEDVQA_DIR%\uv\uv.exe" set "UVEXE=%MEDVQA_DIR%\uv\uv.exe"
exit /b 0

:ended
echo.
if "%CODE%"=="0" (
  echo The app has stopped.
) else (
  echo The app stopped with an error ^(exit code %CODE%^). The messages above say what went wrong.
  echo If they mention Python, install Python 3.12 or 3.14 from https://www.python.org/downloads/
  echo ^(tick "Add python.exe to PATH" in the installer^) and double-click this file again.
)
goto finish

:not_unzipped
echo This file has to be started from the unzipped MedCoFuse-VQA folder (with launch.py and server.py).
echo Right-click the zip file, choose "Extract All...", open the extracted MedCoFuse-VQA folder
echo and double-click "Start on Windows.bat" there.
goto finish

:no_python
echo.
echo Could not set up a private copy of Python (no internet, or security software blocked it).
echo Install Python 3.12 or 3.14 from https://www.python.org/downloads/ (tick "Add python.exe to PATH"
echo in the installer), then double-click this file again.

:finish
echo.
pause