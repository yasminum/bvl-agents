@echo off
cd /d "%~dp0"
echo ========================================================
echo   Lanzando Enjambre Cuantitativo BVL (Streamlit UI)
echo ========================================================
.venv\Scripts\streamlit.exe run app_dashboard.py
pause
