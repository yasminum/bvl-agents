@echo off
cd /d "%~dp0\.."
echo Iniciando Options Quant POC (Bull Put Credit Spreads) en http://localhost:8502 ...
.\.venv\Scripts\streamlit.exe run TRADING\app_options_poc.py --server.port=8502
pause
