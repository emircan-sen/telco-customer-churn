@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo   IBM Telco Churn Karar Destek Sistemi Baslatiliyor...
echo   Tarayicinizda http://localhost:8501 acilacaktir.
echo   Kapatmak icin bu siyah pencereyi kapatabilirsiniz.
echo ============================================================
"C:\Users\emirc\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m streamlit run app/streamlit_app.py --server.port 8501
pause
