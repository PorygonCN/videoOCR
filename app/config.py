import os
import sys

# 兼容 PyInstaller 打包后的路径
if getattr(sys, 'frozen', False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    # app/config.py → app/ → 项目根目录
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 应用目录（app/ 本身）
APP_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
STATIC_DIR = os.path.join(APP_DIR, "static")
INPUT_DIR  = os.path.join(BASE_DIR, "input")
SCRIPTS_DIR = os.path.join(APP_DIR, "scripts")
DB_PATH = os.path.join(BASE_DIR, "data", "tasks.db")

# 抽帧参数：每秒取1帧（可调整）
FRAME_INTERVAL = 1  # 秒

# 文本去重相似度阈值（0~1，越高越严格）
DEDUP_THRESHOLD = 0.85

# 支持的视频格式
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm", ".ts", ".m4v"}

# 确保目录存在
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(INPUT_DIR,  exist_ok=True)
os.makedirs(SCRIPTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
