@echo off
REM ===========================================================================
REM  STEP 2 of 3  --  Check the connection is healthy
REM ===========================================================================
REM  Runs a 5-stage check: package -> terminal -> login -> symbols -> L2 data.
REM  Run this after step 1, using the SERVER name step 1 found for you.
REM
REM  Edit LOGIN and SERVER below before running.
REM ===========================================================================

set LOGIN=52874501
set SERVER=ICMarketsSC-Demo
set PASSWORD_FILE=%USERPROFILE%\.mt5_password.txt

cd /d "%~dp0..\python"

if not exist "%PASSWORD_FILE%" (
    echo.
    echo  Password file not found: %PASSWORD_FILE%
    echo  Create it:  notepad "%PASSWORD_FILE%"
    echo.
    pause
    exit /b 1
)

python -m scripts.mt5_diag --login %LOGIN% --server %SERVER% --password-file "%PASSWORD_FILE%" --symbols EURUSD GBPUSD GOLD %*
echo.
pause
