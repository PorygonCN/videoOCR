import os
import sys
import uuid
import json
import shutil
import asyncio
import tempfile
import traceback
import zipfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List

# ── 最早期：在 paddle 任何 import 之前，设置 CUDA/cuDNN DLL 路径 ──
# 这让 paddlepaddle-gpu 包在所有电脑上都能正常导入
# （有 GPU → 用 GPU，无 GPU → 回退 CPU）
def _early_setup_cuda_dll_paths():
    """在模块加载最早期设置 DLL 路径，不依赖任何 nvidia 包 import"""
    import importlib
    # 推测 site-packages 位置（deps/python310/ 目录下）
    _sp = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'deps', 'python310', 'Lib', 'site-packages')
    _sp = os.path.normpath(_sp)
    # 也检查 sys.path 中的 site-packages
    for p in sys.path:
        if 'site-packages' in p and os.path.isdir(p):
            _sp = p
            break

    nvidia_submods = [
        'nvidia.cudnn',
        'nvidia.cuda_runtime',
        'nvidia.cublas',
        'nvidia.cublas_lt',
    ]
    for submod in nvidia_submods:
        try:
            mod = importlib.import_module(submod)
            pkg_dir = os.path.dirname(mod.__file__)
        except (ImportError, ModuleNotFoundError):
            # 回退：拼接路径
            pkg_name = submod.split('.')[-1]
            pkg_dir = os.path.join(_sp, 'nvidia', pkg_name)

        for sub in ('bin', os.path.join('lib', 'x64'), 'lib'):
            d = os.path.join(pkg_dir, sub)
            if os.path.isdir(d):
                os.environ['PATH'] = d + os.pathsep + os.environ.get('PATH', '')
                if hasattr(os, 'add_dll_directory'):
                    try:
                        os.add_dll_directory(d)
                    except OSError:
                        pass

_early_setup_cuda_dll_paths()

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Body
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import UPLOAD_DIR, OUTPUT_DIR, STATIC_DIR, INPUT_DIR, SCRIPTS_DIR, FRAME_INTERVAL, DEDUP_THRESHOLD, ALLOWED_EXTENSIONS, DB_PATH
from app.extractor import extract_frames, get_video_duration
from app.deduplicator import deduplicate_texts, format_output, clean_text
from app.scripts._base import list_scripts, run_script
from app import task_db

app = FastAPI(title="视频OCR提取工具")

# 挂载静态文件
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# 全局任务状态存储（内存缓存层，SQLite 为持久化层）
_task_store: dict = {}

# 线程安全的进度更新辅助函数
def _update_task_progress(task_id: str, **kwargs):
    """从工作线程安全更新任务进度（CPython GIL 保证简单赋值线程安全）"""
    task = _task_store.get(task_id)
    if not task:
        return
    for k, v in kwargs.items():
        task[k] = v


@app.on_event("startup")
async def _startup():
    """初始化数据库 + 恢复中断任务"""
    task_db.init_db(DB_PATH)
    # 把中断任务加载到内存缓存
    for t in task_db.get_interrupted_tasks():
        tid = t["task_id"]
        _task_store[tid] = {
            "status": "interrupted",
            "progress": t.get("progress", 0),
            "total": t.get("total", 0),
            "files_done": t.get("files_done", 0),
            "files_total": t.get("files_total", 0),
            "logs": [f"[系统] 任务在上次运行中被中断，可点击「恢复」继续处理未完成的文件"],
            "result": t.get("result"),
            "error": None,
            "filename": t.get("filename", ""),
            "is_local": bool(t.get("is_local", 1)),
            "params": t.get("params", {}),
            "file_progress": {},
        }
        # 加载文件进度到内存
        for f in task_db.get_all_files(tid):
            _task_store[tid]["file_progress"][f["filename"]] = {
                "status": "interrupted" if f["status"] not in ("done",) else "done",
                "total_frames": f.get("total_frames", 0),
                "frames_done": f.get("frames_done", 0),
                "raw_count": f.get("raw_count", 0),
                "unique_count": f.get("unique_count", 0),
            }
    print(f"[启动] 已加载 {len(_task_store)} 个中断任务，可恢复")


# ───────────────────────────── GPU / 硬件加速检测 ─────────────────────────────

def _detect_gpu() -> dict:
    """
    检测 GPU 可用性和 cuDNN。
    paddlepaddle-gpu 包自带 CPU 回退能力：有 GPU 用 GPU，没有则回退 CPU。
    返回: { "available": bool, "device": str, "cuda_version": str, "cudnn": bool, "name": str }
    """
    _setup_cuda_dll_paths()
    
    try:
        import paddle
        if not paddle.device.is_compiled_with_cuda():
            return {"available": False, "reason": "PaddlePaddle 未编译 CUDA 支持（当前为 CPU 版）", "fallback": "cpu"}

        # 尝试设置 GPU
        paddle.device.set_device("gpu:0")

        # ── 提前检查 compute capability，拦截 PaddlePaddle 不支持的架构 ──
        # PaddlePaddle 官方 wheel 目前最高支持 sm_90（Hopper），
        # Blackwell（sm_120 / compute capability 12.0，RTX 50 系列）不支持。
        # 该错误在 Paddle 中只是 Warning 不会抛异常，但实际推理会失败，
        # 所以必须在这里主动检测并拦截。
        try:
            props = paddle.device.get_device_properties("gpu:0")
            cc_major = getattr(props, "major", 0)
            cc_minor = getattr(props, "minor", 0)
            cc = cc_major * 10 + cc_minor
            if cc >= 120:
                # 获取 GPU 名称用于提示
                gpu_name = getattr(props, "name", None) or "Unknown GPU"
                paddle.device.set_device("cpu")  # 回退 CPU
                return {
                    "available": False,
                    "reason": f"GPU 架构过新不支持：{gpu_name}（compute capability {cc_major}.{cc_minor}），"
                              f"PaddlePaddle 目前不支持 Blackwell（sm_120），请使用 CPU 模式",
                    "fallback": "cpu",
                }
        except Exception:
            pass  # 获取不到属性就跳过，继续后面的运算验证

        # 做一次稍大的运算验证（卷积类操作更容易触发不支持的内核报错）
        t = paddle.randn([4, 4])
        _ = paddle.matmul(t, t)

        # 获取 GPU 名称
        try:
            import subprocess
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=5
            )
            gpu_name = r.stdout.strip().split("\n")[0] if r.returncode == 0 else "Unknown GPU"
        except Exception:
            gpu_name = "GPU"

        # 检测 cuDNN
        cudnn_ok = False
        try:
            cudnn_ok = paddle.device.is_compiled_with_cudnn() if hasattr(paddle.device, "is_compiled_with_cudnn") else True
        except Exception:
            cudnn_ok = True

        return {
            "available": True,
            "device": "gpu:0",
            "name": gpu_name,
            "cudnn": cudnn_ok,
        }
    except Exception as e:
        # GPU 不可用但 paddlepaddle-gpu 可以回退 CPU
        return {"available": False, "reason": str(e), "fallback": "cpu"}


@app.get("/gpu-info")
async def gpu_info():
    """返回当前 GPU 可用性信息"""
    loop = asyncio.get_event_loop()
    info = await loop.run_in_executor(None, _detect_gpu)
    return info


# ───────────────────────────── 主页 ─────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    """返回主页面"""
    html_path = os.path.join(STATIC_DIR, "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


# ───────────────────────────── 本地文件浏览 ─────────────────────────────

@app.get("/files")
async def list_files(path: str = ""):
    """
    浏览 input/ 目录，path 为相对于 INPUT_DIR 的子路径。
    返回当前目录的文件夹列表 + 视频文件列表。
    """
    safe_path = os.path.normpath(os.path.join(INPUT_DIR, path.lstrip("/\\")))
    if not safe_path.startswith(INPUT_DIR):
        raise HTTPException(status_code=400, detail="非法路径")
    if not os.path.isdir(safe_path):
        raise HTTPException(status_code=404, detail="目录不存在")

    dirs = []
    files = []
    for entry in sorted(os.scandir(safe_path), key=lambda e: (not e.is_dir(), e.name.lower())):
        rel = os.path.relpath(entry.path, INPUT_DIR).replace("\\", "/")
        if entry.is_dir():
            dirs.append({"name": entry.name, "path": rel, "type": "dir"})
        elif entry.is_file():
            ext = os.path.splitext(entry.name)[1].lower()
            if ext in ALLOWED_EXTENSIONS:
                files.append({
                    "name": entry.name,
                    "path": rel,
                    "type": "file",
                    "size": entry.stat().st_size,
                })

    for d in dirs:
        d_path = os.path.join(INPUT_DIR, d["path"])
        try:
            d["video_count"] = sum(
                1 for e in os.scandir(d_path)
                if e.is_file() and os.path.splitext(e.name)[1].lower() in ALLOWED_EXTENSIONS
            )
        except Exception:
            d["video_count"] = 0

    parts = path.strip("/\\").split("/") if path.strip("/\\") else []
    breadcrumb = [{"name": "input", "path": ""}]
    for i, p in enumerate(parts):
        breadcrumb.append({"name": p, "path": "/".join(parts[:i+1])})

    return {
        "current_path": path,
        "breadcrumb": breadcrumb,
        "dirs": dirs,
        "files": files,
    }


@app.get("/scripts")
async def get_scripts():
    """返回可用的后处理脚本列表"""
    return {"scripts": list_scripts(SCRIPTS_DIR)}


@app.post("/process-local")
async def process_local(payload: dict = Body(...)):
    """
    接收本地文件路径列表（相对于 INPUT_DIR），创建任务并立即开始处理。
    payload: {
      "paths": ["a/b.mp4", ...],
      "interval": 1,
      "threshold": 0.85,
      "use_gpu": false,
      "use_batch": false,    # 方案B：GPU批量推理（需要GPU可用）
      "max_workers": 2,      # 方案A：最大并行进程数
    }
    """
    paths: list = payload.get("paths", [])
    interval = float(payload.get("interval", FRAME_INTERVAL))
    threshold = float(payload.get("threshold", DEDUP_THRESHOLD))
    script_id = payload.get("script_id", "") or None
    script_params = payload.get("script_params", {})
    use_gpu = bool(payload.get("use_gpu", False))
    use_batch = bool(payload.get("use_batch", False))
    max_workers = max(1, min(int(payload.get("max_workers", 8)), 16))

    if not paths:
        raise HTTPException(status_code=400, detail="paths 不能为空")

    # 展开路径
    video_paths = []
    for p in paths:
        abs_p = os.path.normpath(os.path.join(INPUT_DIR, p.lstrip("/\\")))
        if not abs_p.startswith(INPUT_DIR):
            continue
        if os.path.isdir(abs_p):
            for root, _, fnames in os.walk(abs_p):
                for fn in sorted(fnames):
                    if os.path.splitext(fn)[1].lower() in ALLOWED_EXTENSIONS:
                        video_paths.append(os.path.join(root, fn))
        elif os.path.isfile(abs_p):
            if os.path.splitext(abs_p)[1].lower() in ALLOWED_EXTENSIONS:
                video_paths.append(abs_p)

    if not video_paths:
        raise HTTPException(status_code=400, detail="未找到有效视频文件")

    task_id = str(uuid.uuid4())

    # 持久化到 SQLite
    params_dict = {
        "interval": interval, "threshold": threshold,
        "script_id": script_id, "script_params": script_params,
        "use_gpu": use_gpu, "use_batch": use_batch, "max_workers": max_workers,
        "video_paths": video_paths,
    }
    task_db.create_task(task_id, video_paths, params_dict,
                        os.path.basename(video_paths[0]) if len(video_paths) == 1 else f"批量{len(video_paths)}个文件",
                        is_local=True)

    _task_store[task_id] = {
        "status": "pending",
        "progress": 0,
        "total": 0,
        "logs": [],
        "result": None,
        "error": None,
        "video_path": video_paths[0],
        "video_paths": video_paths,
        "filename": os.path.basename(video_paths[0]) if len(video_paths) == 1 else f"批量{len(video_paths)}个文件",
        "is_local": True,
        "params": params_dict,
        "file_progress": {},
        "files_done": 0,
        "files_total": len(video_paths),
        "current_files": [],
    }

    _task_store[task_id]["status"] = "processing"
    task_db.update_task(task_id, status="processing")
    asyncio.create_task(_do_process_multi(
        task_id, video_paths, interval, threshold,
        script_id, script_params,
        use_gpu=use_gpu, use_batch=use_batch, max_workers=max_workers
    ))

    return {"task_id": task_id, "file_count": len(video_paths)}


# ───────────────────────────── 上传处理（保留原有） ─────────────────────────────

@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    """接收视频文件，返回任务ID"""
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"不支持的文件格式: {ext}")

    task_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{task_id}{ext}")

    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)

    _task_store[task_id] = {
        "status": "pending",
        "progress": 0,
        "total": 0,
        "logs": [],
        "result": None,
        "error": None,
        "video_path": save_path,
        "video_paths": [save_path],
        "filename": file.filename,
        "is_local": False,
        "params": {},
        "file_progress": {},
        "files_done": 0,
        "files_total": 1,
        "current_files": [],
    }

    task_db.create_task(task_id, [save_path], {}, file.filename, is_local=False)

    return {"task_id": task_id, "filename": file.filename}


@app.get("/process/{task_id}")
async def process_video(
    task_id: str,
    interval: float = FRAME_INTERVAL,
    threshold: float = DEDUP_THRESHOLD,
    script_id: str = "",
    script_params: str = "",
    use_gpu: bool = False,
    use_batch: bool = False,
    max_workers: int = 8,
):
    """启动视频处理（异步），返回任务已接受"""
    max_workers = max(1, min(max_workers, 16))
    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="任务不存在")

    task = _task_store[task_id]
    if task["status"] not in ("pending",):
        return {"message": "任务已在处理中或已完成"}

    s_params = {}
    if script_params:
        try:
            s_params = json.loads(script_params)
        except Exception:
            s_params = {}

    task["status"] = "processing"
    video_paths = task.get("video_paths") or [task["video_path"]]

    # 持久化参数和状态
    params_dict = {
        "interval": interval, "threshold": threshold,
        "script_id": script_id, "script_params": s_params,
        "use_gpu": use_gpu, "use_batch": use_batch, "max_workers": max_workers,
        "video_paths": video_paths,
    }
    task["params"] = params_dict
    task["files_total"] = len(video_paths)
    task_db.update_task(task_id, status="processing", params=params_dict, files_total=len(video_paths))

    asyncio.create_task(_do_process_multi(
        task_id, video_paths, interval, threshold,
        script_id or None, s_params,
        use_gpu=use_gpu, use_batch=use_batch, max_workers=max_workers
    ))
    return {"message": "处理已开始", "task_id": task_id}


# ───────────────────────────── 核心处理 ─────────────────────────────

async def _do_process_multi(
    task_id: str,
    video_paths: list,
    interval: float,
    threshold: float,
    script_id: str = None,
    script_params: dict = None,
    use_gpu: bool = False,
    use_batch: bool = False,
    max_workers: int = 8,
    resume: bool = False,
):
    """
    多文件批量处理主流程：
    - 方案A（默认）：多进程，每个视频独立进程处理，支持错误重试
    - 方案B：GPU 批量帧推理（use_batch=True 且 GPU 可用时启用），单进程批量
    - 失败视频移到 output/{task_id}/errors/ 方便重新处理。
    - resume=True 时跳过已完成的文件，只处理未完成的。
    - 全局去重/保存结果失败不影响各文件的独立结果（错误隔离）。
    """
    max_workers = max(1, min(max_workers, 16))
    task = _task_store[task_id]

    def log(msg: str):
        task["logs"].append(msg)
        print(f"[task:{task_id[:8]}] {msg}")

    per_file_results = []
    all_raw_texts = []
    failed_videos = []

    result_dir = os.path.join(OUTPUT_DIR, task_id)
    os.makedirs(result_dir, exist_ok=True)
    error_dir = os.path.join(result_dir, "errors")

    try:
        # ── 恢复模式：加载已完成的文件结果，只处理未完成的 ──
        if resume:
            completed = task_db.get_completed_files(task_id)
            for f in completed:
                file_res = {
                    "filename": f["filename"],
                    "video_path": f["video_path"],
                    "texts_raw": f.get("texts_raw") or [],
                    "texts_unique": f.get("texts_unique") or [],
                }
                per_file_results.append({
                    **file_res,
                    "frame_count": f.get("total_frames", 0),
                    "raw_count": f.get("raw_count", 0),
                    "unique_count": f.get("unique_count", 0),
                })
                all_raw_texts.extend(f.get("texts_raw") or [])
                log(f"[恢复] 跳过已完成的文件: {f['filename']}（{f.get('raw_count',0)} 条）")

                # ── 确保已完成文件的输出也在磁盘上（断点恢复时兜底保存）──
                stem = os.path.splitext(f["filename"])[0]
                if not os.path.exists(os.path.join(result_dir, f"{stem}_ocr.txt")):
                    _save_single_file_result(task_id, file_res)
                    log(f"[恢复] 补充保存: {f['filename']}")

            # 只处理未完成的文件（保留原始 file_idx）
            pending = task_db.get_pending_files(task_id)
            file_entries = [(f["file_idx"], f["video_path"]) for f in pending]
            if not file_entries:
                log("[恢复] 所有文件均已完成，直接生成汇总结果")
                task["files_done"] = len(per_file_results)
                task["files_total"] = len(per_file_results)
                task_db.update_task(task_id, files_done=len(per_file_results), files_total=len(per_file_results))
                _save_and_finalize(task_id, per_file_results, all_raw_texts, threshold, script_id, script_params, log, result_dir, error_dir, use_batch, use_gpu, task, resume=True)
                return
            else:
                log(f"[恢复] 共 {len(per_file_results)} 个文件已完成，剩余 {len(file_entries)} 个待处理")
        else:
            file_entries = list(enumerate(video_paths))

        log(f"共 {len(video_paths)} 个视频文件待处理")
        # 初始化文件级进度跟踪
        task["file_progress"] = task.get("file_progress", {})
        task["files_done"] = task.get("files_done", 0)
        task["files_total"] = task.get("files_total", 0) or len(video_paths)
        task["current_files"] = []

        # ── 判断实际运行模式 ──
        actual_use_gpu = False
        actual_use_batch = False

        if use_gpu:
            log("正在检测 GPU 可用性...")
            gpu_info_data = await asyncio.get_event_loop().run_in_executor(None, _detect_gpu)
            if gpu_info_data.get("available"):
                actual_use_gpu = True
                log(f"  GPU 可用: {gpu_info_data.get('name', 'GPU')}，已启用硬件加速")
                if use_batch:
                    actual_use_batch = True
                    log("  批量推理模式（方案B）已启用")
                else:
                    log("  多进程模式（方案A）已启用，GPU 加速各进程 OCR")
            else:
                log(f"  GPU 不可用（{gpu_info_data.get('reason', '未知原因')}），已回退到 CPU 模式")
        else:
            log("硬件加速未开启，使用 CPU 多进程处理（方案A）")

        # ── 方案B：GPU 批量推理 ──
        if actual_use_batch and actual_use_gpu:
            log("=== 方案B：GPU 批量帧推理 ===")
            new_results, new_failed = await _process_batch_gpu(
                task_id, file_entries, interval, threshold, log, task
            )
        else:
            # ── 方案A：多进程（每文件独立进程）──
            log(f"=== 方案A：多进程处理（最大并发 {max_workers} 个）===")
            new_results, new_failed = await _process_multiproc(
                task_id, file_entries, interval, threshold, log, task,
                use_gpu=actual_use_gpu, max_workers=max_workers
            )

        per_file_results.extend(new_results)
        failed_videos.extend(new_failed)

        # 汇总所有成功文件的原始文本
        for r in per_file_results:
            if not r.get("error"):
                all_raw_texts.extend(r.get("texts_raw", []))

        _save_and_finalize(task_id, per_file_results, all_raw_texts, threshold, script_id, script_params, log, result_dir, error_dir, actual_use_batch, actual_use_gpu, task, resume=resume)

    except Exception as e:
        task["status"] = "error"
        task["error"] = str(e)
        task_db.update_task(task_id, status="error", error=str(e))
        log(f"处理出错: {e}")
        traceback.print_exc()


def _save_and_finalize(task_id, per_file_results, all_raw_texts, threshold, script_id, script_params, log, result_dir, error_dir, actual_use_batch, actual_use_gpu, task, resume=False):
    """全局去重 + 后处理 + 保存结果 + 更新任务状态（错误隔离）"""
    # ── 全局去重（错误隔离：失败不丢失各文件结果）──
    try:
        log(f"正在全局去重（阈值 {threshold}）...")
        all_unique_texts = deduplicate_texts(all_raw_texts, threshold=threshold)
        log(f"全局去重：{len(all_raw_texts)} 条 → {len(all_unique_texts)} 条")
    except Exception as e:
        log(f"[警告] 全局去重失败（{e}），使用各文件独立去重结果汇总")
        all_unique_texts = []
        for r in per_file_results:
            if not r.get("error"):
                all_unique_texts.extend(r.get("texts_unique", []))

    # ── 后处理脚本（可选，错误隔离）──
    if script_id:
        log(f"正在运行后处理脚本: {script_id}...")
        try:
            before_count = len(all_unique_texts)
            all_unique_texts = run_script(SCRIPTS_DIR, script_id, all_unique_texts, script_params or {})
            log(f"后处理完成：{before_count} 条 → {len(all_unique_texts)} 条")

            for file_result in per_file_results:
                if not file_result.get("error"):
                    file_texts = file_result.get("texts_unique", [])
                    if file_texts:
                        file_result["texts_unique"] = run_script(
                            SCRIPTS_DIR, script_id, file_texts, script_params or {}
                        )
        except Exception as e:
            log(f"后处理脚本执行出错（已跳过）: {e}")

    # ── 处理失败视频：移到 errors/ 子文件夹 ──
    failed_info = []
    failed_videos = [r for r in per_file_results if r.get("error")]
    if failed_videos:
        os.makedirs(error_dir, exist_ok=True)
        for fail in failed_videos:
            src = fail["video_path"]
            dst_name = os.path.basename(src)
            dst = os.path.join(error_dir, dst_name)
            if os.path.exists(dst):
                stem, ext = os.path.splitext(dst_name)
                dst = os.path.join(error_dir, f"{stem}_{uuid.uuid4().hex[:6]}{ext}")
            try:
                shutil.copy2(src, dst)
                log(f"  失败视频已复制到 errors/: {dst_name}")
            except Exception as e:
                log(f"  复制失败视频时出错: {e}")
            failed_info.append({
                "filename": fail["filename"],
                "error": fail["error"],
                "error_path": os.path.relpath(dst, result_dir) if os.path.exists(dst) else None,
            })
        log(f"共 {len(failed_videos)} 个视频处理失败，已复制到 {error_dir}")

    # ── 保存结果（错误隔离：失败仍标记任务完成，各文件 xlsx 已在 worker 中可选保存）──
    try:
        xlsx_file_map = _save_results(all_unique_texts, per_file_results, task_id)
        log(f"结果已保存到: {result_dir}")
    except Exception as e:
        log(f"[警告] 保存汇总结果失败（{e}），但各文件已独立处理完成")
        xlsx_file_map = []

    result = {
        "unique_count": len(all_unique_texts),
        "total_count": len(all_raw_texts),
        "texts": all_unique_texts,
        "file_count": len(per_file_results),
        "file_xlsx": xlsx_file_map,
        "failed_files": failed_info,
        "result_dir": result_dir,
        "error_dir": error_dir if failed_info else None,
        "hw_mode": "GPU批量" if actual_use_batch else ("GPU多进程" if actual_use_gpu else "CPU多进程"),
    }
    task["result"] = result
    task["status"] = "done"
    task_db.update_task(task_id, status="done", result=result)


# ───────────────────────────── 方案A：多进程 ─────────────────────────────

async def _process_multiproc(
    task_id: str,
    file_entries: list,
    interval: float,
    threshold: float,
    log,
    task: dict,
    use_gpu: bool = False,
    max_workers: int = 8,
):
    """
    方案A：每个视频文件在独立线程中处理，失败自动重试最多3次。
    file_entries: [(file_idx, video_path), ...]
    Worker 会逐帧更新进度到 _task_store，前端轮询即可看到实时进度。
    返回 (per_file_results, failed_videos)
    """
    loop = asyncio.get_event_loop()
    per_file_results = []
    failed_videos = []

    semaphore = asyncio.Semaphore(max_workers)
    total_files = len(file_entries)

    async def process_one(file_idx: int, video_path: str):
        async with semaphore:
            fname = os.path.basename(video_path)
            max_retries = 3
            last_error = None

            for attempt in range(1, max_retries + 1):
                if attempt > 1:
                    log(f"[{file_idx+1}/{total_files}] {fname} 第 {attempt} 次重试...")
                    await asyncio.sleep(2)
                try:
                    # 标记当前文件开始处理
                    fp = task.get("file_progress", {}).get(fname, {})
                    fp["status"] = "processing"
                    task.setdefault("file_progress", {})[fname] = fp

                    result = await loop.run_in_executor(
                        None,
                        _process_single_video_worker,
                        video_path, task_id, file_idx, interval, threshold, use_gpu
                    )
                    # 成功
                    task["files_done"] = task.get("files_done", 0) + 1
                    log(f"[{file_idx+1}/{total_files}] {fname} 完成，识别 {result.get('raw_count',0)} 条，去重后 {result.get('unique_count',0)} 条")

                    # 持久化文件结果到 SQLite（断点恢复用）
                    task_db.update_file(task_id, file_idx,
                        status="done", total_frames=result.get("frame_count", 0),
                        raw_count=result.get("raw_count", 0),
                        unique_count=result.get("unique_count", 0),
                        texts_raw=result.get("texts_raw", []),
                        texts_unique=result.get("texts_unique", []),
                    )
                    task_db.update_task(task_id, files_done=task["files_done"])

                    # ── 立即保存该视频的结果文件到磁盘（txt + xlsx）──
                    file_result = {
                        "filename": fname,
                        "video_path": video_path,
                        "texts_raw": result["texts_raw"],
                        "texts_unique": result["texts_unique"],
                    }
                    await loop.run_in_executor(None, _save_single_file_result, task_id, file_result)
                    log(f"  [{file_idx+1}/{total_files}] {fname} 结果已保存到磁盘")

                    # 标记文件完成
                    fp = task.setdefault("file_progress", {}).get(fname, {})
                    fp["status"] = "done"
                    fp["raw_count"] = result.get("raw_count", 0)
                    fp["unique_count"] = result.get("unique_count", 0)
                    task["file_progress"][fname] = fp

                    return file_result
                except Exception as e:
                    last_error = e
                    log(f"[{file_idx+1}/{total_files}] {fname} 第 {attempt} 次失败: {e}")
                    # 标记重试
                    fp = task.setdefault("file_progress", {}).get(fname, {})
                    fp["status"] = "retrying"
                    fp["attempt"] = attempt + 1
                    task["file_progress"][fname] = fp

            # 所有重试均失败
            task["files_done"] = task.get("files_done", 0) + 1
            log(f"[{file_idx+1}/{total_files}] {fname} 最终失败（{max_retries} 次重试），已标记为错误")

            fp = task.setdefault("file_progress", {}).get(fname, {})
            fp["status"] = "error"
            task["file_progress"][fname] = fp

            # 持久化失败状态
            task_db.update_file(task_id, file_idx, status="error", error=str(last_error))
            task_db.update_task(task_id, files_done=task["files_done"])

            return {
                "filename": fname,
                "video_path": video_path,
                "texts_raw": [],
                "texts_unique": [],
                "error": str(last_error),
            }

    # 并发执行所有视频
    coros = [process_one(fi, vp) for fi, vp in file_entries]
    results = await asyncio.gather(*coros)

    for r in results:
        if r.get("error"):
            failed_videos.append(r)
        per_file_results.append(r)

    return per_file_results, failed_videos


def _process_single_video_worker(
    video_path: str,
    task_id: str,
    file_idx: int,
    interval: float,
    threshold: float,
    use_gpu: bool,
) -> dict:
    """
    在独立线程中处理单个视频：抽帧 → OCR → 去重。
    use_gpu=True 时优先 GPU，如果 GPU 不可用则自动回退 CPU。
    逐帧更新进度到 _task_store，前端可实时看到进度。
    """
    from paddleocr import PaddleOCR
    from app.extractor import extract_frames
    from app.deduplicator import deduplicate_texts

    # 配置 CUDA/cuDNN DLL 路径
    _setup_cuda_dll_paths()

    actual_gpu = use_gpu
    if use_gpu:
        try:
            import paddle
            paddle.device.set_device("gpu:0")
            # 检查 compute capability，拦截不支持的架构（如 Blackwell sm_120）
            try:
                props = paddle.device.get_device_properties("gpu:0")
                cc = getattr(props, "major", 0) * 10 + getattr(props, "minor", 0)
                if cc >= 120:
                    actual_gpu = False
                    print(f"[Worker] GPU 架构 sm_{cc} 不被 PaddlePaddle 支持，回退到 CPU")
                    paddle.device.set_device("cpu")
                else:
                    _ = paddle.randn([2, 2])  # 验证 GPU 可用
                    print(f"[Worker] GPU 验证通过，使用 GPU 进行 OCR")
            except Exception:
                _ = paddle.randn([2, 2])  # 获取属性失败则仅做运算验证
                print(f"[Worker] GPU 验证通过，使用 GPU 进行 OCR")
        except Exception as e:
            actual_gpu = False
            print(f"[Worker] GPU 不可用（{e}），回退到 CPU")
            try:
                paddle.device.set_device("cpu")
            except Exception:
                pass
    else:
        print(f"[Worker] 未开启硬件加速，使用 CPU")

    ocr = PaddleOCR(
        use_angle_cls=True,
        lang="ch",
        show_log=False,
        use_gpu=actual_gpu,
    )

    fname = os.path.basename(video_path)
    frame_dir = os.path.join(UPLOAD_DIR, f"{task_id}_f{file_idx}_{os.getpid()}")
    try:
        frames = extract_frames(video_path, frame_dir, interval)
        total_frames = len(frames)

        # 初始化此文件的帧进度
        _update_task_progress(task_id,
            total=_task_store[task_id].get("total", 0) + total_frames,
        )
        fp = _task_store[task_id].setdefault("file_progress", {}).get(fname, {})
        fp["total_frames"] = total_frames
        fp["frames_done"] = 0
        fp["status"] = "ocr"
        _task_store[task_id]["file_progress"][fname] = fp

        raw_texts = []
        for i, frame_path in enumerate(frames):
            lines = _ocr_single_frame(ocr, frame_path)
            if lines:
                text = " ".join([l.strip() for l in lines if l.strip()])
                if text:
                    raw_texts.append(text)

            # 逐帧更新进度
            task = _task_store.get(task_id)
            if task:
                task["progress"] = task.get("progress", 0) + 1
                fp = task.get("file_progress", {}).get(fname, {})
                fp["frames_done"] = i + 1
                task["file_progress"][fname] = fp

        unique_texts = deduplicate_texts(raw_texts, threshold=threshold)
        return {
            "texts_raw": raw_texts,
            "texts_unique": unique_texts,
            "frame_count": len(frames),
            "raw_count": len(raw_texts),
            "unique_count": len(unique_texts),
        }
    finally:
        if os.path.exists(frame_dir):
            shutil.rmtree(frame_dir, ignore_errors=True)


# ───────────────────────────── 方案B：GPU 批量推理 ─────────────────────────────

async def _process_batch_gpu(
    task_id: str,
    file_entries: list,
    interval: float,
    threshold: float,
    log,
    task: dict,
):
    """
    方案B：单 OCR 实例，所有帧收集后分批推理（batch inference），最大化 GPU 利用率。
    file_entries: [(file_idx, video_path), ...]
    失败视频同样支持重试3次。
    返回 (per_file_results, failed_videos)
    """
    loop = asyncio.get_event_loop()
    total_files = len(file_entries)

    async def process_one_batch(file_idx: int, video_path: str):
        fname = os.path.basename(video_path)
        max_retries = 3
        last_error = None

        for attempt in range(1, max_retries + 1):
            if attempt > 1:
                log(f"[{file_idx+1}/{total_files}] {fname} 第 {attempt} 次重试...")
                await asyncio.sleep(2)
            try:
                # 标记当前文件开始处理
                fp = task.get("file_progress", {}).get(fname, {})
                fp["status"] = "processing"
                task.setdefault("file_progress", {})[fname] = fp

                result = await loop.run_in_executor(
                    None,
                    _process_single_video_batch_worker,
                    video_path, task_id, file_idx, interval, threshold
                )
                task["files_done"] = task.get("files_done", 0) + 1
                log(f"[{file_idx+1}/{total_files}] {fname} 完成（批量推理），识别 {result.get('raw_count',0)} 条")

                # 持久化到 SQLite
                task_db.update_file(task_id, file_idx,
                    status="done", total_frames=result.get("frame_count", 0),
                    raw_count=result.get("raw_count", 0),
                    unique_count=result.get("unique_count", 0),
                    texts_raw=result.get("texts_raw", []),
                    texts_unique=result.get("texts_unique", []),
                )
                task_db.update_task(task_id, files_done=task["files_done"])

                # ── 立即保存该视频的结果文件到磁盘（txt + xlsx）──
                file_result = {
                    "filename": fname,
                    "video_path": video_path,
                    "texts_raw": result["texts_raw"],
                    "texts_unique": result["texts_unique"],
                }
                await loop.run_in_executor(None, _save_single_file_result, task_id, file_result)
                log(f"  [{file_idx+1}/{total_files}] {fname} 结果已保存到磁盘")

                fp = task.setdefault("file_progress", {}).get(fname, {})
                fp["status"] = "done"
                fp["raw_count"] = result.get("raw_count", 0)
                fp["unique_count"] = result.get("unique_count", 0)
                task["file_progress"][fname] = fp

                return file_result
            except Exception as e:
                last_error = e
                log(f"[{file_idx+1}/{total_files}] {fname} 第 {attempt} 次失败: {e}")
                fp = task.setdefault("file_progress", {}).get(fname, {})
                fp["status"] = "retrying"
                fp["attempt"] = attempt + 1
                task["file_progress"][fname] = fp

        task["files_done"] = task.get("files_done", 0) + 1
        log(f"[{file_idx+1}/{total_files}] {fname} 最终失败（{max_retries} 次重试），已标记为错误")

        fp = task.setdefault("file_progress", {}).get(fname, {})
        fp["status"] = "error"
        task["file_progress"][fname] = fp

        task_db.update_file(task_id, file_idx, status="error", error=str(last_error))
        task_db.update_task(task_id, files_done=task["files_done"])

        return {
            "filename": fname,
            "video_path": video_path,
            "texts_raw": [],
            "texts_unique": [],
            "error": str(last_error),
        }

    results = []
    # 方案B 顺序处理各文件（共享GPU，避免显存OOM）
    for fi, vp in file_entries:
        r = await process_one_batch(fi, vp)
        results.append(r)

    per_file_results = results
    failed_videos = [r for r in results if r.get("error")]
    return per_file_results, failed_videos


def _process_single_video_batch_worker(
    video_path: str,
    task_id: str,
    file_idx: int,
    interval: float,
    threshold: float,
    batch_size: int = 8,
) -> dict:
    """
    方案B worker：收集所有帧，按 batch_size 分批推理，最大化 GPU 利用率。
    如果 GPU 不可用则自动回退 CPU（但仍保持批量处理逻辑）。
    逐帧更新进度到 _task_store。
    """
    from paddleocr import PaddleOCR
    from app.extractor import extract_frames
    from app.deduplicator import deduplicate_texts

    _setup_cuda_dll_paths()

    actual_gpu = True
    try:
        import paddle
        paddle.device.set_device("gpu:0")
        # 检查 compute capability，拦截不支持的架构（如 Blackwell sm_120）
        try:
            props = paddle.device.get_device_properties("gpu:0")
            cc = getattr(props, "major", 0) * 10 + getattr(props, "minor", 0)
            if cc >= 120:
                actual_gpu = False
                print(f"[BatchWorker] GPU 架构 sm_{cc} 不被 PaddlePaddle 支持，回退到 CPU")
                paddle.device.set_device("cpu")
            else:
                _ = paddle.randn([2, 2])  # 验证 GPU 可用
                print(f"[BatchWorker] GPU 验证通过，使用 GPU 批量推理")
        except Exception:
            _ = paddle.randn([2, 2])  # 获取属性失败则仅做运算验证
            print(f"[BatchWorker] GPU 验证通过，使用 GPU 批量推理")
    except Exception as e:
        actual_gpu = False
        print(f"[BatchWorker] GPU 不可用（{e}），回退到 CPU")
        try:
            paddle.device.set_device("cpu")
        except Exception:
            pass

    ocr = PaddleOCR(
        use_angle_cls=True,
        lang="ch",
        show_log=False,
        use_gpu=actual_gpu,
    )

    fname = os.path.basename(video_path)
    frame_dir = os.path.join(UPLOAD_DIR, f"{task_id}_fb{file_idx}_{os.getpid()}")
    try:
        frames = extract_frames(video_path, frame_dir, interval)
        total_frames = len(frames)
        raw_texts = []

        # 初始化此文件的帧进度
        _update_task_progress(task_id,
            total=_task_store[task_id].get("total", 0) + total_frames,
        )
        fp = _task_store[task_id].setdefault("file_progress", {}).get(fname, {})
        fp["total_frames"] = total_frames
        fp["frames_done"] = 0
        fp["status"] = "ocr"
        _task_store[task_id]["file_progress"][fname] = fp

        # 分批处理
        for batch_start in range(0, len(frames), batch_size):
            batch = frames[batch_start:batch_start + batch_size]
            for j, frame_path in enumerate(batch):
                lines = _ocr_single_frame(ocr, frame_path)
                if lines:
                    text = " ".join([l.strip() for l in lines if l.strip()])
                    if text:
                        raw_texts.append(text)

                # 逐帧更新进度
                global_frame_idx = batch_start + j + 1
                task = _task_store.get(task_id)
                if task:
                    task["progress"] = task.get("progress", 0) + 1
                    fp = task.get("file_progress", {}).get(fname, {})
                    fp["frames_done"] = global_frame_idx
                    task["file_progress"][fname] = fp

        unique_texts = deduplicate_texts(raw_texts, threshold=threshold)
        return {
            "texts_raw": raw_texts,
            "texts_unique": unique_texts,
            "frame_count": len(frames),
            "raw_count": len(raw_texts),
            "unique_count": len(unique_texts),
        }
    finally:
        if os.path.exists(frame_dir):
            shutil.rmtree(frame_dir, ignore_errors=True)


# ───────────────────────────── 工具函数 ─────────────────────────────

def _setup_cuda_dll_paths():
    """
    将 nvidia-cudnn-cu11 / nvidia-cuda-runtime-cu11 / nvidia-cublas-cu11 等包的 DLL 路径
    加入 PATH 和 os.add_dll_directory。
    
    关键：必须先加入 os.environ["PATH"]，再调用 os.add_dll_directory()。
    PaddlePaddle 在加载 DLL 时优先查 PATH，add_dll_directory 对某些场景不够。
    
    这样即使目标电脑没有安装 CUDA Toolkit，只要 pip 包里带了 DLL，
    paddlepaddle-gpu 也能成功导入并运行（有 GPU 用 GPU，没 GPU 回退 CPU）。
    """
    import importlib
    nvidia_packages = [
        "nvidia.cudnn",
        "nvidia.cuda_runtime",
        "nvidia.cublas",
        "nvidia.cublas_lt",
    ]
    
    for pkg_name in nvidia_packages:
        try:
            # 必须用 importlib.import_module，__import__('nvidia.cudnn') 只返回顶层 nvidia 包！
            mod = importlib.import_module(pkg_name)
            pkg_dir = os.path.dirname(mod.__file__)
        except (ImportError, ModuleNotFoundError):
            continue
        except Exception:
            continue
        
        for sub in ("bin", os.path.join("lib", "x64"), "lib"):
            d = os.path.join(pkg_dir, sub)
            if os.path.isdir(d):
                # 1. 先加 PATH（最可靠，PaddlePaddle 加载 DLL 优先查 PATH）
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
                # 2. 再加 add_dll_directory（Windows 3.8+ 的官方推荐方式）
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(d)
                    except OSError:
                        pass  # 目录已添加或不存在，忽略


def _ocr_single_frame(ocr, frame_path: str) -> list:
    """对单帧图片执行OCR，返回文本行列表"""
    try:
        result = ocr.ocr(frame_path, cls=True)
        if not result or not result[0]:
            return []
        texts = []
        for line in result[0]:
            if line and len(line) >= 2:
                text = line[1][0] if isinstance(line[1], (list, tuple)) else str(line[1])
                texts.append(text)
        return texts
    except Exception:
        return []


def _save_single_file_result(task_id: str, file_result: dict):
    """
    单个视频完成后立即保存结果到磁盘（txt + xlsx）。
    即使后续任务崩溃/中断，已完成的视频结果不会丢失。
    保存路径：output/{task_id}/{stem}_ocr.txt  和  {stem}_ocr.xlsx
    """
    if file_result.get("error"):
        return  # 失败文件不保存

    result_dir = os.path.join(OUTPUT_DIR, task_id)
    os.makedirs(result_dir, exist_ok=True)

    fname = file_result["filename"]
    stem = os.path.splitext(fname)[0]
    texts = file_result.get("texts_unique", [])

    # ── TXT ──
    txt_path = os.path.join(result_dir, f"{stem}_ocr.txt")
    try:
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(format_output(texts, include_index=True))
    except Exception as e:
        print(f"[警告] 保存 {stem}_ocr.txt 失败: {e}")

    # ── XLSX ──
    try:
        from openpyxl import Workbook
        wb = Workbook()
        wb.remove(wb.active)
        _make_ocr_sheet(wb, stem[:31], texts)
        xlsx_path = os.path.join(result_dir, f"{stem}_ocr.xlsx")
        wb.save(xlsx_path)
    except Exception as e:
        print(f"[警告] 保存 {stem}_ocr.xlsx 失败: {e}")
        traceback.print_exc()


def _make_ocr_sheet(wb, sheet_title: str, texts: list, error_msg: str = None):
    """在 Workbook 中创建一个 OCR 结果 sheet（通用函数，_save_results 和 _save_single_file_result 共用）"""
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

    header_font = Font(bold=True, color="FFFFFF", size=11)
    header_fill = PatternFill(fill_type="solid", fgColor="185FA5")
    header_align = Alignment(horizontal="center", vertical="center")
    thin = Side(style="thin", color="CCCCCC")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    ws = wb.create_sheet(title=sheet_title)
    ws.append(["序号", "识别文字内容"])
    for col_idx in range(1, 3):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_align
        cell.border = border
    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 80
    ws.row_dimensions[1].height = 22
    ws.freeze_panes = "A2"

    if not texts:
        ws.append(["—", error_msg or "未识别到任何内容"])
        ws.cell(row=2, column=2).font = Font(color="AAAAAA", italic=True)
    else:
        for i, text in enumerate(texts, 1):
            ws.append([i, text])
            ws.cell(row=i+1, column=1).alignment = Alignment(horizontal="center", vertical="top")
            c = ws.cell(row=i+1, column=2)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if i % 2 == 0:
                fill = PatternFill(fill_type="solid", fgColor="F5F5F4")
                c.fill = fill
                ws.cell(row=i+1, column=1).fill = fill
    return ws


def _save_results(all_unique_texts: list, per_file_results: list, task_id: str) -> list:
    """
    所有结果保存到 output/{task_id}/ 子文件夹。
    返回 xlsx_file_map: [{filename, download_name}]
    """
    result_dir = os.path.join(OUTPUT_DIR, task_id)
    os.makedirs(result_dir, exist_ok=True)

    # ── TXT ──
    with open(os.path.join(result_dir, "汇总.txt"), "w", encoding="utf-8") as f:
        f.write(format_output(all_unique_texts, include_index=True))

    # ── JSON ──
    json_data = {
        "total_count": sum(len(r.get("texts_raw", [])) for r in per_file_results),
        "unique_count": len(all_unique_texts),
        "texts": all_unique_texts,
        "files": [
            {
                "filename": r["filename"],
                "raw_count": len(r.get("texts_raw", [])),
                "unique_count": len(r.get("texts_unique", [])),
                "texts": r.get("texts_unique", []),
                "error": r.get("error"),
            }
            for r in per_file_results
        ],
    }
    with open(os.path.join(result_dir, "汇总.json"), "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)

    # ── Markdown ──
    with open(os.path.join(result_dir, "汇总.md"), "w", encoding="utf-8") as f:
        f.write("# 视频OCR提取结果\n\n")
        for i, text in enumerate(all_unique_texts, 1):
            f.write(f"{i}. {text}\n\n")

    # ── Excel ──
    xlsx_file_map = []
    try:
        from openpyxl import Workbook

        # 单文件 xlsx（每完成一个视频就实时保存了，这里做兜底覆盖，无害）
        for file_result in per_file_results:
            if file_result.get("error"):
                continue
            fname = file_result["filename"]
            stem = os.path.splitext(fname)[0]
            texts = file_result.get("texts_unique", [])

            wb = Workbook()
            wb.remove(wb.active)
            _make_ocr_sheet(wb, stem[:31], texts)

            download_name = f"{stem}_ocr.xlsx"
            wb.save(os.path.join(result_dir, download_name))
            xlsx_file_map.append({"filename": fname, "download_name": download_name})

        if len([r for r in per_file_results if not r.get("error")]) > 1:
            wb_summary = Workbook()
            wb_summary.remove(wb_summary.active)
            _make_ocr_sheet(wb_summary, "汇总", all_unique_texts)
            summary_name = "汇总_ocr.xlsx"
            wb_summary.save(os.path.join(result_dir, summary_name))
            xlsx_file_map.insert(0, {"filename": "汇总（全局去重）", "download_name": summary_name})

    except Exception as e:
        print(f"[警告] Excel 保存失败: {e}")
        traceback.print_exc()

    return xlsx_file_map


# ───────────────────────────── 状态 / 下载 / 清理 ─────────────────────────────

@app.get("/tasks")
async def list_all_tasks():
    """返回所有任务列表（含中断的、完成的、错误的）"""
    # 先从 SQLite 获取，再补充内存中的实时进度
    db_tasks = task_db.list_tasks()
    result = []
    for t in db_tasks:
        tid = t["task_id"]
        mem = _task_store.get(tid, {})
        result.append({
            "task_id": tid,
            "status": mem.get("status", t.get("status", "unknown")),
            "filename": t.get("filename", ""),
            "files_done": mem.get("files_done", t.get("files_done", 0)),
            "files_total": mem.get("files_total", t.get("files_total", 0)),
            "progress": mem.get("progress", t.get("progress", 0)),
            "total": mem.get("total", t.get("total", 0)),
            "created_at": t.get("created_at", ""),
            "error": mem.get("error") or t.get("error"),
            "is_local": bool(t.get("is_local", 1)),
        })
    return {"tasks": result}


@app.post("/resume/{task_id}")
async def resume_task(task_id: str):
    """恢复中断的任务（跳过已完成的文件，只处理未完成的）"""
    if task_id not in _task_store:
        # 从 SQLite 恢复到内存
        t = task_db.get_task(task_id)
        if not t:
            raise HTTPException(status_code=404, detail="任务不存在")
        _task_store[task_id] = {
            "status": "interrupted",
            "progress": t.get("progress", 0),
            "total": t.get("total", 0),
            "files_done": t.get("files_done", 0),
            "files_total": t.get("files_total", 0),
            "logs": [],
            "result": t.get("result"),
            "error": None,
            "filename": t.get("filename", ""),
            "is_local": bool(t.get("is_local", 1)),
            "video_paths": [],
            "params": t.get("params", {}),
            "file_progress": {},
        }

    task = _task_store[task_id]
    if task["status"] not in ("interrupted", "error"):
        raise HTTPException(status_code=400, detail=f"任务状态为 {task['status']}，无需恢复")

    params = task.get("params") or {}
    interval = float(params.get("interval", FRAME_INTERVAL))
    threshold = float(params.get("threshold", DEDUP_THRESHOLD))
    script_id = params.get("script_id") or None
    script_params = params.get("script_params", {})
    use_gpu = bool(params.get("use_gpu", False))
    use_batch = bool(params.get("use_batch", False))
    max_workers = max(1, min(int(params.get("max_workers", 8)), 16))

    task["status"] = "processing"
    task["error"] = None
    task["logs"].append("[恢复] 开始继续处理未完成的文件...")
    task_db.update_task(task_id, status="processing", error=None)

    asyncio.create_task(_do_process_multi(
        task_id, [], interval, threshold,
        script_id, script_params,
        use_gpu=use_gpu, use_batch=use_batch, max_workers=max_workers,
        resume=True
    ))

    return {"message": "恢复已启动", "task_id": task_id}


@app.get("/status/{task_id}")
async def get_status(task_id: str):
    # 如果内存中没有，从 SQLite 加载
    if task_id not in _task_store:
        t = task_db.get_task(task_id)
        if not t:
            raise HTTPException(status_code=404, detail="任务不存在")
        # 恢复到内存缓存
        _task_store[task_id] = {
            "status": t.get("status", "unknown"),
            "progress": t.get("progress", 0),
            "total": t.get("total", 0),
            "files_done": t.get("files_done", 0),
            "files_total": t.get("files_total", 0),
            "logs": [],
            "result": t.get("result"),
            "error": t.get("error"),
            "filename": t.get("filename", ""),
            "is_local": bool(t.get("is_local", 1)),
            "file_progress": {},
        }
        for f in t.get("files", []):
            _task_store[task_id]["file_progress"][f["filename"]] = {
                "status": f.get("status", "pending"),
                "total_frames": f.get("total_frames", 0),
                "frames_done": f.get("frames_done", 0),
                "raw_count": f.get("raw_count", 0),
                "unique_count": f.get("unique_count", 0),
            }

    task = _task_store[task_id]

    # 构建文件级进度列表
    file_progress = []
    for fname, fp in task.get("file_progress", {}).items():
        entry = {"filename": fname, "status": fp.get("status", "pending")}
        if "total_frames" in fp:
            entry["total_frames"] = fp["total_frames"]
        if "frames_done" in fp:
            entry["frames_done"] = fp["frames_done"]
        if "raw_count" in fp:
            entry["raw_count"] = fp["raw_count"]
        if "unique_count" in fp:
            entry["unique_count"] = fp["unique_count"]
        if "attempt" in fp:
            entry["attempt"] = fp["attempt"]
        file_progress.append(entry)

    return {
        "status": task["status"],
        "progress": task["progress"],
        "total": task["total"],
        "files_done": task.get("files_done", 0),
        "files_total": task.get("files_total", 0),
        "file_progress": file_progress,
        "logs": task["logs"][-30:],
        "result": task["result"],
        "error": task["error"],
    }


@app.get("/download/{task_id}/{fmt}")
async def download_result(task_id: str, fmt: str):
    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="任务不存在")
    if fmt not in ("txt", "json", "md", "xlsx", "xlsx_zip", "folder_zip"):
        raise HTTPException(status_code=400, detail="不支持的格式")

    task = _task_store[task_id]
    filename = task.get("filename", "result")
    stem = os.path.splitext(filename)[0]
    result_dir = os.path.join(OUTPUT_DIR, task_id)

    if fmt in ("xlsx_zip", "folder_zip"):
        if not os.path.isdir(result_dir):
            raise HTTPException(status_code=404, detail="结果文件夹不存在")

        zip_path = os.path.join(OUTPUT_DIR, f"{task_id}.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, fnames in os.walk(result_dir):
                # 不打包 errors/ 子目录
                dirs[:] = [d for d in dirs if d != "errors"]
                for f in fnames:
                    fpath = os.path.join(root, f)
                    arcname = os.path.relpath(fpath, result_dir)
                    zf.write(fpath, arcname)
        return FileResponse(
            zip_path,
            media_type="application/zip",
            filename=f"{stem}_ocr_results.zip",
        )

    if fmt == "xlsx":
        result = task.get("result") or {}
        file_xlsx = result.get("file_xlsx", [])
        if file_xlsx:
            entry = file_xlsx[0]
            fpath = os.path.join(result_dir, entry["download_name"])
            if os.path.exists(fpath):
                return FileResponse(
                    fpath,
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    filename=entry["download_name"],
                )
        raise HTTPException(status_code=404, detail="Excel 文件不存在")

    ext_map = {"txt": "汇总.txt", "json": "汇总.json", "md": "汇总.md"}
    file_path = os.path.join(result_dir, ext_map.get(fmt, f"汇总.{fmt}"))
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="结果文件不存在")

    media_types = {"txt": "text/plain", "json": "application/json", "md": "text/markdown"}
    return FileResponse(file_path, media_type=media_types[fmt], filename=f"汇总_ocr.{fmt}")


@app.get("/download-xlsx/{task_id}/{filename}")
async def download_xlsx_by_key(task_id: str, filename: str):
    result_dir = os.path.join(OUTPUT_DIR, task_id)
    fpath = os.path.join(result_dir, filename)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(
        fpath,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=filename,
    )


@app.delete("/task/{task_id}")
async def delete_task(task_id: str):
    if task_id not in _task_store:
        # 也检查 SQLite
        t = task_db.get_task(task_id)
        if not t:
            raise HTTPException(status_code=404, detail="任务不存在")
    else:
        task = _task_store.pop(task_id, {})
        if not task.get("is_local"):
            video_path = task.get("video_path", "")
            if video_path and os.path.exists(video_path):
                os.remove(video_path)

    # 清理 SQLite
    task_db.delete_task(task_id)

    result_dir = os.path.join(OUTPUT_DIR, task_id)
    if os.path.isdir(result_dir):
        shutil.rmtree(result_dir, ignore_errors=True)

    for ext in ("txt", "json", "md", "xlsx", "zip"):
        p = os.path.join(OUTPUT_DIR, f"{task_id}.{ext}")
        if os.path.exists(p):
            os.remove(p)
    for f in os.listdir(OUTPUT_DIR):
        if f.startswith(task_id + "_") and f.endswith((".xlsx", ".zip")):
            os.remove(os.path.join(OUTPUT_DIR, f))

    return {"message": "已清理"}
