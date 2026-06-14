"""
打包入口文件：供 PyInstaller 使用
双击打包后的 VideoOCR.exe 即可启动服务并打开浏览器
"""
import os
import sys
import webbrowser
import threading
import time

# 确保工作目录是可执行文件所在目录（PyInstaller 打包后必须）
if getattr(sys, 'frozen', False):
    os.chdir(os.path.dirname(sys.executable))

# ── 在任何 paddle import 之前，设置 CUDA/cuDNN DLL 路径 ──
# 这确保 paddlepaddle-gpu 能在所有电脑上正常导入
# （有 GPU → 用 GPU，无 GPU → 自动回退 CPU）
try:
    _base = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) \
        else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _site_packages = os.path.join(_base, 'deps', 'python310', 'Lib', 'site-packages')
    # 逐个 nvidia 子包查找 bin/ 目录
    for pkg_subdir in ('cudnn', 'cuda_runtime', 'cublas', 'cublas_lt'):
        for sub in ('bin', os.path.join('lib', 'x64'), 'lib'):
            d = os.path.join(_site_packages, 'nvidia', pkg_subdir, sub)
            if os.path.isdir(d):
                os.environ['PATH'] = d + os.pathsep + os.environ.get('PATH', '')
                if hasattr(os, 'add_dll_directory'):
                    try:
                        os.add_dll_directory(d)
                    except OSError:
                        pass
except Exception:
    pass  # 非打包环境或无 nvidia 包，忽略

# 延迟打开浏览器
def open_browser():
    time.sleep(2.5)
    webbrowser.open("http://127.0.0.1:8765")

t = threading.Thread(target=open_browser, daemon=True)
t.start()

# 启动 uvicorn
import uvicorn
uvicorn.run("app.main:app", host="127.0.0.1", port=8765)
