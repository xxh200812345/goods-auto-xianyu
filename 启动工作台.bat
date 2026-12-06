@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    echo [ERROR] 未找到虚拟环境 .venv\Scripts\python.exe
    echo 请先在项目根目录执行: python -m venv .venv ^&^& .venv\Scripts\pip install -e ".[dev]"
    pause
    exit /b 1
)

if not exist "data\logs" mkdir "data\logs"
if not defined GOODS_DB_PATH (
    if exist "data\batch_47_full.db" (
        set "GOODS_DB_PATH=%~dp0data\batch_47_full.db"
    ) else (
        set "GOODS_DB_PATH=%~dp0data\goods.db"
    )
)

set "PORT=8502"
echo ============================================================
echo   谷子识别查价 · 5 页一站式可视化工作台
echo   访问地址: http://localhost:%PORT%
echo   工作库:   %GOODS_DB_PATH%
echo   日志文件: %~dp0data\logs\workbench.log
echo ============================================================
echo.

start "" "http://localhost:%PORT%"
"%PY_EXE%" -m streamlit run src\reviewer\web.py --server.port %PORT% --server.headless true
pause
