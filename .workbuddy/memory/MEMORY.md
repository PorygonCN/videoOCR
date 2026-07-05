# videoOCR 项目记忆

## 项目概述
视频抽帧OCR提取工具，本地Web服务，支持打包发布，自动适配 GPU/CPU。

## 技术栈
- 后端：FastAPI + uvicorn，端口 8765
- OCR：PaddleOCR 2.7.3，中英文离线识别
- PaddlePaddle：paddlepaddle-gpu 2.6.2（GPU版，含CPU回退）
- 抽帧：系统 ffmpeg，subprocess调用
- 去重：difflib.SequenceMatcher，阈值0.85
- 打包：PyInstaller --onedir

## GPU/CPU 自动适配
- paddlepaddle-gpu 可在有 GPU 的电脑上用 GPU，无 GPU 自动回退 CPU
- CUDA/cuDNN DLL 通过 pip 包自带（nvidia-cudnn-cu11、nvidia-cuda-runtime-cu11、nvidia-cublas-cu11）
- 无需系统级安装 CUDA Toolkit
- **关键陷阱**：`__import__('nvidia.cudnn')` 只返回顶层 `nvidia` 包！必须用 `importlib.import_module('nvidia.cudnn')` 才能获取子包
- _early_setup_cuda_dll_paths() 和 _setup_cuda_dll_paths() 均使用 importlib
- 前端 GPU 检测仅显示"可用"状态提示，不自动开启开关，由用户手动选择是否启用加速
- /gpu-info 接口返回 GPU 可用性、显卡名、cuDNN 状态
- 方案A：多进程并行（CPU/GPU均可），方案B：GPU批量推理（仅GPU可用时）
- Worker 中会输出 GPU/CPU 使用状态日志
- **Blackwell 架构不兼容**：RTX 50 系列（compute capability 12.0 / sm_120）不被 PaddlePaddle 支持（官方 wheel 无 sm_120 内核，且报错只是 Warning 不抛异常）。_detect_gpu() 和两个 Worker 中通过 paddle.device.get_device_properties() 提前检查 cc>=120 并回退 CPU

## 目录结构
```
videoOCR/
├── deps/                     # ── 依赖部分（大文件，少更新，首次部署复制一次即可）──
│   ├── python310/            # 内嵌Python 3.10（含paddlepaddle-gpu+nvidia DLL包）
│   └── ffmpeg/               # 内嵌ffmpeg
├── app/                      # ── 应用部分（频繁更新，直接替换整个 app/ 即可）──
│   ├── main.py               # FastAPI 主程序
│   ├── config.py             # 配置（BASE_DIR=项目根, APP_DIR=app/）
│   ├── extractor.py          # ffmpeg抽帧
│   ├── deduplicator.py       # 文本去重
│   ├── static/index.html     # 前端
│   ├── scripts/              # 后处理脚本
│   │   ├── _base.py
│   │   └── fixed_freq_dedup.py
│   ├── run_server.py         # 打包入口
│   ├── build.bat             # 打包脚本
│   └── requirements.txt      # 依赖版本记录
├── start.bat                 # 启动脚本（根目录唯一入口）
├── input/                    # [运行时自动创建] 本地视频输入
├── output/                   # [运行时自动创建] 结果输出
└── uploads/                  # [运行时自动创建] 临时上传
```

## 部署更新策略
- **只改应用代码时**：复制 `app/` + `start.bat` 到目标电脑即可（<1MB）
- **依赖有变更时**：需要重新复制整个 `deps/` 目录
- deps/ 约 3-4 GB（python310 ~3GB + ffmpeg ~100MB），app/ 不到 100KB

## Python 版本注意事项
- 系统是 Python 3.14，不兼容 PaddleOCR
- 项目内嵌 Python 3.10.11 embeddable（deps/python310/ 目录，已预装所有依赖）
- 关键版本约束：numpy<2.0、opencv-python-headless==4.8.1.78、paddlepaddle-gpu==2.6.2
- CUDA DLL包：nvidia-cudnn-cu11==8.9.5.29、nvidia-cuda-runtime-cu11==11.8.89
- start.bat / build.bat 均指向 deps/python310/python.exe，无需系统 Python
