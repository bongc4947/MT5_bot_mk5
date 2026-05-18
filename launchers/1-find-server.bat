@echo off
REM ===========================================================================
REM  STEP 1 of 3  --  Find your broker's server name
REM ===========================================================================
REM  Your MT5 account lives on ONE specific server (e.g. ICMarketsSC-Demo03).
REM  This tool tries every known server name with your login + password and
REM  tells you which one works. Run this first.
REM
REM  SETUP (do this once):
REM    1. Put your MT5 password in a text file. Open Notepad, type ONLY the
REM       password, save as:   %USERPROFILE%\.mt5_password.txt
REM    2. Edit the LOGIN number below to match your MT5 account number.
REM ===========================================================================

set LOGIN=52874501
set PASSWORD_FILE=%USERPROFILE%\.mt5_password.txt
set BROKER=icmarkets

cd /d "%~dp0..\python"

if not exist "%PASSWORD_FILE%" (
    echo.
    echo  Password file not found: %PASSWORD_FILE%
    echo  Create it:  notepad "%PASSWORD_FILE%"   ^(type your password, save^)
    echo.
    pause
    exit /b 1
)

python -m scripts.find_server --login %LOGIN% --password-file "%PASSWORD_FILE%" --broker %BROKER% %*
echo.
pause
