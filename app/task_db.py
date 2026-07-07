"""
任务持久化层 — 基于 SQLite。

两张表：
  tasks       — 任务级状态、参数、结果
  task_files  — 每个视频文件的处理进度和 OCR 结果（断点恢复用）

设计原则：
  - SQLite 为持久化层，内存 _task_store 为运行时缓存
  - Worker 每完成一个文件就写 task_files，崩溃也能恢复
  - 启动时把 status='processing' 的任务标记为 'interrupted'，前端可恢复
"""

import os
import json
import sqlite3
import threading
from datetime import datetime
from typing import Optional

# 线程安全的 SQLite 连接（FastAPI + ThreadPoolExecutor 共用）
_db_path: str = ""
_lock = threading.Lock()


def init_db(db_path: str):
    """初始化数据库，创建表 + 恢复中断任务。应在应用启动时调用。"""
    global _db_path
    _db_path = db_path
    with _lock, _get_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS tasks (
            task_id     TEXT PRIMARY KEY,
            status      TEXT NOT NULL DEFAULT 'pending',
            progress    INTEGER DEFAULT 0,
            total       INTEGER DEFAULT 0,
            files_done  INTEGER DEFAULT 0,
            files_total INTEGER DEFAULT 0,
            params      TEXT,
            result      TEXT,
            error       TEXT,
            filename    TEXT,
            is_local    INTEGER DEFAULT 1,
            created_at  TEXT,
            updated_at  TEXT
        );

        CREATE TABLE IF NOT EXISTS task_files (
            task_id      TEXT,
            file_idx     INTEGER,
            filename     TEXT,
            video_path   TEXT,
            status       TEXT DEFAULT 'pending',
            total_frames INTEGER DEFAULT 0,
            frames_done  INTEGER DEFAULT 0,
            raw_count    INTEGER DEFAULT 0,
            unique_count INTEGER DEFAULT 0,
            error        TEXT,
            attempts     INTEGER DEFAULT 0,
            texts_raw    TEXT,
            texts_unique TEXT,
            PRIMARY KEY (task_id, file_idx)
        );

        CREATE INDEX IF NOT EXISTS idx_task_files_task ON task_files(task_id);
        CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);
        """)

        # 恢复中断任务：processing → interrupted
        conn.execute(
            "UPDATE tasks SET status='interrupted', updated_at=? "
            "WHERE status IN ('processing', 'pending')",
            (_now(),)
        )


def _get_conn() -> sqlite3.Connection:
    """获取一个新的 SQLite 连接（每次调用新建，用完即关，避免线程问题）"""
    conn = sqlite3.connect(_db_path, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")  # WAL 模式，并发读写更好
    return conn


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ──────────────────────────── 任务级操作 ────────────────────────────

def create_task(task_id: str, video_paths: list, params: dict, filename: str, is_local: bool = True):
    """新建任务记录"""
    with _lock, _get_conn() as conn:
        conn.execute(
            "INSERT INTO tasks (task_id, status, files_total, params, filename, is_local, created_at, updated_at) "
            "VALUES (?, 'pending', ?, ?, ?, ?, ?, ?)",
            (task_id, len(video_paths), json.dumps(params, ensure_ascii=False),
             filename, 1 if is_local else 0, _now(), _now())
        )
        # 写入各文件记录
        for i, vp in enumerate(video_paths):
            conn.execute(
                "INSERT INTO task_files (task_id, file_idx, filename, video_path, status) "
                "VALUES (?, ?, ?, ?, 'pending')",
                (task_id, i, os.path.basename(vp), vp)
            )


def update_task(task_id: str, **fields):
    """更新任务字段（任意子集）"""
    if not fields:
        return
    fields["updated_at"] = _now()
    # result/params/error 等 JSON 字段自动序列化
    for k in ("result", "params"):
        if k in fields and not isinstance(fields[k], str):
            fields[k] = json.dumps(fields[k], ensure_ascii=False)

    cols = ", ".join(f"{k}=?" for k in fields)
    vals = list(fields.values()) + [task_id]
    with _lock, _get_conn() as conn:
        conn.execute(f"UPDATE tasks SET {cols} WHERE task_id=?", vals)


def get_task(task_id: str) -> Optional[dict]:
    """读取任务完整信息（含文件列表）"""
    with _lock, _get_conn() as conn:
        row = conn.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        if not row:
            return None
        task = dict(row)
        # 反序列化 JSON 字段
        for k in ("params", "result"):
            v = task.get(k)
            if v and isinstance(v, str):
                try:
                    task[k] = json.loads(v)
                except Exception:
                    pass
        # 文件列表
        files = conn.execute(
            "SELECT * FROM task_files WHERE task_id=? ORDER BY file_idx", (task_id,)
        ).fetchall()
        task["files"] = [dict(f) for f in files]
        return task


def list_tasks(status: str = None) -> list:
    """列出所有任务（可按状态过滤），最新在前"""
    with _lock, _get_conn() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM tasks WHERE status=? ORDER BY created_at DESC", (status,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC"
            ).fetchall()
        tasks = []
        for row in rows:
            t = dict(row)
            for k in ("params", "result"):
                v = t.get(k)
                if v and isinstance(v, str):
                    try:
                        t[k] = json.loads(v)
                    except Exception:
                        pass
            tasks.append(t)
        return tasks


def delete_task(task_id: str):
    """删除任务及其文件记录"""
    with _lock, _get_conn() as conn:
        conn.execute("DELETE FROM task_files WHERE task_id=?", (task_id,))
        conn.execute("DELETE FROM tasks WHERE task_id=?", (task_id,))


def get_interrupted_tasks() -> list:
    """获取所有中断的任务（用于启动恢复）"""
    return list_tasks("interrupted")


# ──────────────────────────── 文件级操作 ────────────────────────────

def update_file(task_id: str, file_idx: int, **fields):
    """更新某个文件的处理状态"""
    if not fields:
        return
    # texts_raw/texts_unique 等 list 字段自动序列化
    for k in ("texts_raw", "texts_unique"):
        if k in fields and not isinstance(fields[k], str):
            fields[k] = json.dumps(fields[k], ensure_ascii=False)

    cols = ", ".join(f"{k}=?" for k in fields)
    vals = list(fields.values()) + [task_id, file_idx]
    with _lock, _get_conn() as conn:
        conn.execute(
            f"UPDATE task_files SET {cols} WHERE task_id=? AND file_idx=?", vals
        )


def get_pending_files(task_id: str) -> list:
    """获取任务中尚未成功完成的文件（status != 'done'）"""
    with _lock, _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM task_files WHERE task_id=? AND status!='done' ORDER BY file_idx",
            (task_id,)
        ).fetchall()
        return [dict(r) for r in rows]


def get_completed_files(task_id: str) -> list:
    """获取任务中已完成的文件（含 OCR 结果）"""
    with _lock, _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM task_files WHERE task_id=? AND status='done' ORDER BY file_idx",
            (task_id,)
        ).fetchall()
        result = []
        for r in rows:
            f = dict(r)
            for k in ("texts_raw", "texts_unique"):
                v = f.get(k)
                if v and isinstance(v, str):
                    try:
                        f[k] = json.loads(v)
                    except Exception:
                        f[k] = []
            result.append(f)
        return result


def get_all_files(task_id: str) -> list:
    """获取任务的所有文件记录"""
    with _lock, _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM task_files WHERE task_id=? ORDER BY file_idx", (task_id,)
        ).fetchall()
        return [dict(r) for r in rows]
