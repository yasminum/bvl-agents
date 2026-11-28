@echo off
cd /d "%~dp0"
if not exist .venv (
  echo [setup] creando entorno virtual...
  py -3 -m venv .venv
  .venv\Scripts\python -m pip install -q --upgrade pip
  .venv\Scripts\python -m pip install -q -r requirements.txt
)
echo [run] abriendo dashboard Enjambre Sinaptico BVL...
.venv\Scripts\streamlit.exe run app_dashboard.py
pause
