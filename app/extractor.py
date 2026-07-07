import subprocess
import os
import sys
import shutil
import tempfile
from typing import Callable, Optional


def _get_ffmpeg_dir() -> str:
    """获取 ffmpeg 可执行文件所在目录，优先使用项目内的 ffmpeg"""
    # 打包后：exe 同级目录下的 ffmpeg/bin/
    if getattr(sys, 'frozen', False):
        base = os.path.dirname(sys.executable)
    else:
        # 开发模式：项目根目录
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local_bin = os.path.join(base, "ffmpeg", "bin")
    if os.path.isfile(os.path.join(local_bin, "ffmpeg.exe")):
        return local_bin
    return ""


def _ffmpeg_cmd(name: str) -> str:
    """返回 ffmpeg/ffprobe 的完整路径（项目内优先，否则用系统 PATH）"""
    local_dir = _get_ffmpeg_dir()
    if local_dir:
        full_path = os.path.join(local_dir, f"{name}.exe")
        if os.path.isfile(full_path):
            return full_path
    return name  # fallback to system PATH


def get_video_duration(video_path: str) -> float:
    """用 ffprobe 获取视频时长（秒）"""
    cmd = [
        _ffmpeg_cmd("ffprobe"), "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    try:
        return float(result.stdout.strip())
    except Exception:
        return 0.0


def extract_frames(
    video_path: str,
    output_dir: str,
    interval: float = 1.0,
    progress_callback: Optional[Callable[[int, int], None]] = None
) -> list:
    """
    用 ffmpeg 按固定时间间隔抽帧，返回帧图片路径列表。
    interval: 每隔多少秒抽一帧
    """
    os.makedirs(output_dir, exist_ok=True)
    frame_pattern = os.path.join(output_dir, "frame_%06d.jpg")

    # ffmpeg 抽帧命令
    cmd = [
        _ffmpeg_cmd("ffmpeg"), "-y",
        "-i", video_path,
        "-vf", f"fps=1/{interval}",
        "-q:v", "2",
        frame_pattern
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 抽帧失败: {proc.stderr}")

    frames = sorted([
        os.path.join(output_dir, f)
        for f in os.listdir(output_dir)
        if f.endswith(".jpg")
    ])
    return frames
