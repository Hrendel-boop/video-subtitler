
@echo off
chcp 65001 >nul
title Video Processing Platform

set "PROJECT_DIR=C:\Users\user\video-subtitler"

echo ========================================
echo       VIDEO PROCESSING PLATFORM
echo ========================================
echo.

if not exist "%PROJECT_DIR%\venv\Scripts\python.exe" (
    echo [ERROR] Python environment not found!
    pause
    exit /b 1
)

if not exist "%PROJECT_DIR%\frontend\package.json" (
    echo [ERROR] Frontend directory not found!
    pause
    exit /b 1
)

echo [1/3] Starting FastAPI backend...
start "Video Platform - Backend" /D "%PROJECT_DIR%" cmd /k ".\venv\Scripts\python.exe -m uvicorn backend.main:app --reload"

echo [2/3] Starting React frontend...
start "Video Platform - Frontend" /D "%PROJECT_DIR%\frontend" cmd /k "npm run dev"

echo [3/3] Waiting for frontend...

powershell -NoProfile -ExecutionPolicy Bypass -Command "$url='http://localhost:5173'; for($i=0; $i -lt 40; $i++) { try { $r=Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2; if($r.StatusCode -eq 200) { Start-Process $url; exit 0 } } catch {}; Start-Sleep -Seconds 1 }; Write-Host 'Frontend did not respond in time.'"

echo.
echo Startup sequence completed.
echo Frontend: http://localhost:5173
echo Backend: http://127.0.0.1:8000
echo.
pause
