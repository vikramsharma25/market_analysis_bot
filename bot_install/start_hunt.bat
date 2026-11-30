@echo off
cd /d "%~dp0\.."
python -c "import ccxt, pandas, numpy, rich, questionary, smartmoneyconcepts, requests, scipy" 2>nul
if errorlevel 1 (
    echo Installing Hunt dependencies into system Python...
    python -m pip install -r requirements.txt
)
echo Starting Hunt Web Dashboard...
python main.py --web
pause
