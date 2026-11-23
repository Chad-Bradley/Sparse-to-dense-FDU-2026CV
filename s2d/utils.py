"""通用工具：随机种子、目录、JSON、运行环境快照、DataLoader worker 初始化。"""

from __future__ import annotations

import json
import os
import platform
import random
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def format_duration(seconds: float) -> str:
    """把秒数格式化成 HH:MM:SS，用于进度行和 ETA。"""
    seconds = max(0, int(round(float(seconds))))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return "{:02d}:{:02d}:{:02d}".format(hours, minutes, secs)


def set_seed(seed: int) -> None:
    """固定所有随机源。

    注意：这里只保证 Python / NumPy / PyTorch 的随机数一致。
    CUDA 卷积本身仍有非确定性（cudnn benchmark / 原子加），
    如果要做严格可复现实验，还需要：
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    但那会牺牲速度，默认不开，在实验记录里注明即可。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id: int) -> None:
    """让每个 DataLoader worker 拥有不同的 NumPy 随机流。

    不设置的话，fork 出来的 worker 会继承父进程同一个种子，
    多个 worker 的稀疏采样/增广会完全一致，等于浪费了并行采样。
    把 worker_id 混进 PyTorch 的 base seed，保证每轮、每个 worker 都不同。
    """
    base_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed((base_seed + worker_id) % (2 ** 32))


def ensure_dir(path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path) -> None:
    path = Path(path)
    if path.parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _git(*args):
    """执行一条 git 命令；不在仓库里或 git 不可用时返回空字符串。"""
    try:
        result = subprocess.run(
            ["git"] + list(args), capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def collect_run_info(extra=None) -> dict:
    """记录一次运行的环境快照，用于实验追溯（写进 run_info.json）。

    关键字段是 git commit + dirty 标记：没有它，事后无法判断某个结果
    到底由哪一份代码产生。`dirty` 只看已跟踪文件，避免本地的 runs/ 输出
    把每次运行都标成「脏」。
    """
    commit = _git("rev-parse", "HEAD")
    info = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": list(sys.argv),
        "cwd": os.getcwd(),
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "git": {
            "commit": commit,
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        },
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": (torch.backends.cudnn.version()
                          if torch.backends.cudnn.is_available() else None),
        "devices": [torch.cuda.get_device_name(i)
                    for i in range(torch.cuda.device_count())]
                   if torch.cuda.is_available() else [],
    }
    if extra:
        info.update(extra)
    return info
