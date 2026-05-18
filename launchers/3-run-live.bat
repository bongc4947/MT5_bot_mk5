@echo off
REM ===========================================================================
REM  STEP 3 of 3  --  Run the trading system
REM ===========================================================================
REM  Starts the live loop: it reads the market, runs the AI model, sizes each
REM  trade, manages exits, and watches risk. Run this only after steps 1 and 2
REM  have both succeeded.
REM
REM  Edit LOGIN and SERVER below (use the SERVER name step 1 found).
REM
REM  SAFE FIRST RUN: this defaults to --dry-run, which simulates everything
REM  without sending a single real order. Remove --dry-run only when you are
REM  ready to trade for real.
REM ===========================================================================

set LOGIN=52874501
set SERVER=ICMarketsSC-Demo
set PASSWORD_FILE=%USERPROFILE%\.mt5_password.txt
set MODE=--dry-run

cd /d "%~dp0..\python"

if not exist "%PASSWORD_FILE%" (
    echo.
    echo  Password file not found: %PASSWORD_FILE%
    echo  Create it:  notepad "%PASSWORD_FILE%"
    echo.
    pause
    exit /b 1
)

python -m scripts.run_live --login %LOGIN% --server %SERVER% --password-file "%PASSWORD_FILE%" %MODE% %*
echo.
pause
