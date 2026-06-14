@echo off
chcp 65001 >nul
title 视频OCR工具 - 打包

echo ===========================================
echo   视频 OCR 提取工具  PyInstaller 打包
echo ===========================================
echo.

REM 切换到项目根目录（build.bat 在 app/ 内，需返回上一级）
cd /d "%~dp0.."

REM 优先使用 deps 内置的 ffmpeg
if exist "%cd%\deps\ffmpeg\bin\ffmpeg.exe" (
    set "PATH=%cd%\deps\ffmpeg\bin;%PATH%"
)

set "PYTHON_EXE=%cd%\deps\python310\python.exe"

if not exist "%PYTHON_EXE%" (
    echo [错误] 未找到内置 Python，请确认 deps\python310 目录完整
    pause
    exit /b 1
)

REM 检查 pyinstaller
"%PYTHON_EXE%" -m PyInstaller --version >nul 2>&1
if errorlevel 1 (
    echo [提示] 正在安装 PyInstaller...
    "%PYTHON_EXE%" -m pip install pyinstaller
)

REM 预热 PaddleOCR 模型
echo [步骤1] 预热 PaddleOCR 模型（首次需要联网下载，约 50MB）...
"%PYTHON_EXE%" -c "from paddleocr import PaddleOCR; PaddleOCR(use_angle_cls=True, lang='ch', show_log=False)"
if errorlevel 1 (
    echo [错误] PaddleOCR 模型下载失败，请检查网络连接
    pause
    exit /b 1
)
echo [完成] 模型已缓存
echo.

echo [步骤2] 开始 PyInstaller 打包...
"%PYTHON_EXE%" -m PyInstaller ^
  --name "VideoOCR" ^
  --onedir ^
  --noconfirm ^
  --add-data "app;app" ^
  --collect-all paddleocr ^
  --collect-all paddlepaddle ^
  --hidden-import uvicorn.logging ^
  --hidden-import uvicorn.loops ^
  --hidden-import uvicorn.loops.auto ^
  --hidden-import uvicorn.protocols ^
  --hidden-import uvicorn.protocols.http ^
  --hidden-import uvicorn.protocols.http.auto ^
  --hidden-import uvicorn.protocols.websockets ^
  --hidden-import uvicorn.protocols.websockets.auto ^
  --hidden-import uvicorn.lifespan ^
  --hidden-import uvicorn.lifespan.on ^
  app\run_server.py

if errorlevel 1 (
    echo [错误] 打包失败，请检查上方错误信息
    pause
    exit /b 1
)

echo.
echo [成功] 打包完成！输出目录: dist\VideoOCR\
echo [提示] 将 dist\VideoOCR\ 整个文件夹 + deps\ 目录一起复制到目标电脑即可使用
echo.
pause
