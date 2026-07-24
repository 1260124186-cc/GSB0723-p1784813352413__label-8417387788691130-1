# -*- coding: utf-8 -*-
"""
复现性工具：统一随机种子 + 运行环境指纹采集

研究场景下「结果难复现」通常来自两处：
  1. 全局随机数发生器 (numpy / random / PYTHONHASHSEED) 未固定；
  2. 两台机器的依赖版本、BLAS 线程数、平台不一致，却无从追溯。

本模块负责在**入口层**统一解决这两点，而不侵入 core/ 与 algorithms/：
  - seed_everything() 在实验开始前固定所有 RNG；
  - collect_env_manifest() 采集可追溯的环境指纹；
  - write_run_manifest() 把「种子 + 配置 + 环境」落盘到结果目录，
    使任意一次 run 都能被另一台机器按图索骥地复现。
"""

import os
import sys
import json
import random
import platform
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Union

import logging

logger = logging.getLogger(__name__)

# 需要固定线程数的常见 BLAS / OpenMP 环境变量。
# 不同的线程数会改变浮点归约顺序，导致两台机器出现微小数值差异。
_DETERMINISM_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def enforce_single_thread() -> None:
    """
    将 BLAS / OpenMP 线程数固定为 1。

    仅当调用方未显式设置时才写入，尊重用户的手动覆盖。
    应在 import numpy 之前调用效果最佳（CLI 入口已保证这一点）。
    """
    for var in _DETERMINISM_ENV:
        os.environ.setdefault(var, "1")


def seed_everything(seed: Optional[int]) -> Optional[int]:
    """
    固定所有随机源，保证同一 seed 在两台机器上得到一致结果。

    覆盖 Python 内置 random、numpy 全局 RNG 以及 PYTHONHASHSEED。
    注意：这是对**全局** RNG 的兜底固定；算法内部若接收 seed 参数，
    仍会各自独立设种，本函数不改变其行为，只消除「入口处未设种」的隐患。

    Args:
        seed: 随机种子。None 表示不固定（保持原生随机行为）。

    Returns:
        实际使用的种子，None 表示未固定。
    """
    if seed is None:
        logger.warning("未指定随机种子，本次运行结果不保证可复现")
        return None

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        logger.warning("numpy 未安装，跳过 numpy 随机种子设置")

    logger.info(f"已固定随机种子: {seed}")
    return seed


def _installed_versions() -> Dict[str, str]:
    """采集关键依赖的实际安装版本，用于比对两台机器是否一致。"""
    packages = [
        "numpy", "scipy", "opencv-python", "Pillow",
        "matplotlib", "numba", "llvmlite", "PyYAML",
    ]
    versions: Dict[str, str] = {}
    try:
        import importlib.metadata as md
    except ImportError:  # pragma: no cover - 兼容极旧环境
        return versions

    for pkg in packages:
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = "NOT_INSTALLED"
    return versions


def _git_revision() -> Optional[str]:
    """采集当前代码版本，方便定位「代码变了导致结果变了」。"""
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
        )
        dirty = subprocess.call(
            ["git", "diff", "--quiet"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
        )
        suffix = "-dirty" if dirty != 0 else ""
        return rev.decode().strip() + suffix
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return None


def collect_env_manifest() -> Dict[str, Any]:
    """
    采集可追溯的运行环境指纹。

    这是「结果对不上时，先比环境」的依据：两台机器各跑一次 doctor 或实验，
    diff 两份 manifest 即可快速看出是 numpy 版本、线程数还是平台不同。
    """
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "git_revision": _git_revision(),
        "packages": _installed_versions(),
        "thread_env": {v: os.environ.get(v) for v in _DETERMINISM_ENV},
    }


def _hash_config(config: Dict[str, Any]) -> str:
    """对配置做稳定哈希，作为「这次实验用了哪套参数」的短标识。"""
    blob = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def write_run_manifest(output_dir: Union[str, Path],
                       *,
                       mode: str,
                       seed: Optional[int],
                       config: Optional[Dict[str, Any]] = None,
                       filename: str = "run_manifest.json") -> Path:
    """
    将本次运行的「模式 + 种子 + 配置指纹 + 环境指纹」落盘。

    Args:
        output_dir: 结果输出目录。
        mode: 运行方式 (dev / experiment / benchmark)。
        seed: 本次使用的随机种子。
        config: 本次实验配置（可选），仅记录其哈希与内容用于追溯。
        filename: 清单文件名。

    Returns:
        写入的清单文件路径。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "mode": mode,
        "seed": seed,
        "config_hash": _hash_config(config) if config else None,
        "config": config,
        "environment": collect_env_manifest(),
    }

    path = output_dir / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, default=str)

    logger.info(f"运行清单已写入: {path}")
    return path
