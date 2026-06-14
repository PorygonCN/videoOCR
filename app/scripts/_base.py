"""
后处理脚本基类与加载器。

每个脚本是一个 .py 文件，放在 scripts/ 目录下，需要定义：
  - NAME: str        脚本显示名称
  - DESCRIPTION: str 脚本功能说明
  - process(texts: list, params: dict) -> list
      texts:  去重后的文本列表
      params: 前端传入的参数（可选）
      返回:   处理后的文本列表

脚本文件名不能以 _ 开头（_base.py 等为内部文件，会被跳过）。
"""

import os
import importlib.util
import sys


def _load_script_module(filepath: str):
    """动态加载一个脚本文件，返回模块对象（或 None）"""
    fname = os.path.basename(filepath)
    if fname.startswith("_") or not fname.endswith(".py"):
        return None

    module_name = f"scripts.{fname[:-3]}"
    try:
        spec = importlib.util.spec_from_file_location(module_name, filepath)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # 校验必要属性
        _ = mod.NAME
        _ = mod.DESCRIPTION
        _ = mod.process
        return mod
    except Exception as e:
        print(f"[警告] 加载脚本 {fname} 失败: {e}")
        return None


def list_scripts(scripts_dir: str) -> list:
    """
    扫描 scripts/ 目录，返回可用脚本列表。
    每项: { id, name, description, params }
    """
    results = []
    if not os.path.isdir(scripts_dir):
        return results

    for fname in sorted(os.listdir(scripts_dir)):
        if fname.startswith("_") or not fname.endswith(".py"):
            continue
        filepath = os.path.join(scripts_dir, fname)
        mod = _load_script_module(filepath)
        if mod is None:
            continue

        script_id = fname[:-3]  # 去掉 .py
        params = getattr(mod, "PARAMS", [])  # 可选参数定义

        results.append({
            "id": script_id,
            "name": mod.NAME,
            "description": mod.DESCRIPTION,
            "params": params,
        })

    return results


def run_script(scripts_dir: str, script_id: str, texts: list, params: dict = None) -> list:
    """
    执行指定脚本，返回处理后的文本列表。
    """
    filepath = os.path.join(scripts_dir, f"{script_id}.py")
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"脚本不存在: {script_id}")

    mod = _load_script_module(filepath)
    if mod is None:
        raise RuntimeError(f"脚本加载失败: {script_id}")

    return mod.process(texts, params or {})
