@echo off
chcp 65001 >nul
title 视频OCR提取工具

echo ===========================================
echo   视频 OCR 提取工具  启动中...
echo ===========================================
echo.

REM 切换到脚本所在目录（项目根目录）
cd /d "%~dp0"

REM ── 依赖路径（deps/ 目录） ──

REM 优先使用 deps 内置的 ffmpeg
if exist "%~dp0deps\ffmpeg\bin\ffmpeg.exe" (
    set "PATH=%~dp0deps\ffmpeg\bin;%PATH%"
    echo [提示] 使用内置 ffmpeg
)

REM 添加 nvidia CUDA/cuDNN DLL 路径（让 GPU 版在无系统 CUDA Toolkit 的电脑也能运行）
set "NVIDIA_DLL=%~dp0deps\python310\Lib\site-packages"
if exist "%NVIDIA_DLL%\nvidia\cudnn\bin" set "PATH=%NVIDIA_DLL%\nvidia\cudnn\bin;%PATH%"
if exist "%NVIDIA_DLL%\nvidia\cuda_runtime\bin" set "PATH=%NVIDIA_DLL%\nvidia\cuda_runtime\bin;%PATH%"
if exist "%NVIDIA_DLL%\nvidia\cublas\bin" set "PATH=%NVIDIA_DLL%\nvidia\cublas\bin;%PATH%"
if exist "%NVIDIA_DLL%\nvidia\cublas_lt\bin" set "PATH=%NVIDIA_DLL%\nvidia\cublas_lt\bin;%PATH%"

REM 使用 deps 内置的 Python 3.10
set "PYTHON_EXE=%~dp0deps\python310\python.exe"

REM 检查内置 Python 是否存在
if not exist "%PYTHON_EXE%" (
    echo [错误] 未找到内置 Python，请确认 deps\python310 目录完整
    pause
    exit /b 1
)

REM 检查 ffmpeg 是否可用
ffmpeg -version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 ffmpeg，请将 ffmpeg 放到 deps\ffmpeg\bin\ 目录下
    pause
    exit /b 1
)

echo [提示] 使用内置 Python 3.10 启动服务...
echo [提示] 服务地址: http://127.0.0.1:8765
echo [提示] 按 Ctrl+C 可停止服务
echo.

REM 延迟2秒后自动打开浏览器
start /min "" cmd /c "timeout /t 2 >nul && start http://127.0.0.1:8765"

REM 启动 Web 服务（从 app 包加载）
"%PYTHON_EXE%" -m uvicorn app.main:app --host 127.0.0.1 --port 8765

pause
