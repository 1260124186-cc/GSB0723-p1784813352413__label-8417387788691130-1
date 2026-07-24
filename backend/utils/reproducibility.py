# -*- coding: utf-8 -*-
"""
可复现性模块：全局随机种子设置、环境快照、实验标识

确保不同机器、不同时间运行相同配置能得到一致结果。
"""

import os
import sys
import random
import hashlib
import json
import platform
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

import numpy as np


def set_global_seed(seed: Optional[int]) -> Dict[str, Any]:
    if seed is None:
        return {'seed_set': False, 'seed': None}

    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    try:
        import numba
        os.environ['NUMBA_ENABLE_AVX'] = '0'
    except ImportError:
        pass

    return {'seed_set': True, 'seed': seed}


def capture_environment_snapshot() -> Dict[str, Any]:
    snapshot = {
        'timestamp': datetime.now().isoformat(),
        'python_version': platform.python_version(),
        'python_executable': sys.executable,
        'platform': platform.platform(),
        'architecture': platform.machine(),
        'cpu_count': os.cpu_count(),
        'cwd': str(Path.cwd()),
        'packages': {}
    }

    packages = [
        ('numpy', lambda m: m.__version__),
        ('scipy', lambda m: m.__version__),
        ('numba', lambda m: m.__version__),
        ('cv2', lambda m: m.__version__),
        ('matplotlib', lambda m: m.__version__),
        ('yaml', lambda m: m.__version__),
        ('PIL', lambda m: m.__version__),
    ]

    for name, get_ver in packages:
        try:
            mod = __import__(name)
            snapshot['packages'][name] = get_ver(mod)
        except ImportError:
            snapshot['packages'][name] = None

    env_vars = [
        'NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
        'OPENBLAS_NUM_THREADS', 'PYTHONHASHSEED', 'NUMBA_CACHE_DIR',
        'MPLBACKEND',
    ]
    snapshot['env_vars'] = {k: os.environ.get(k) for k in env_vars if os.environ.get(k)}

    return snapshot


def compute_config_hash(config: Dict[str, Any]) -> str:
    config_str = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(config_str.encode('utf-8')).hexdigest()[:16]


def create_experiment_id(config: Dict[str, Any], seed: Optional[int] = None) -> str:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    config_hash = compute_config_hash(config)
    seed_str = f"_s{seed}" if seed is not None else ""
    return f"exp_{timestamp}_{config_hash}{seed_str}"


def save_environment_snapshot(output_dir: Path, config: Dict[str, Any],
                               seed: Optional[int] = None,
                               experiment_id: Optional[str] = None) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    snapshot = capture_environment_snapshot()
    snapshot['config'] = _make_serializable(config)
    snapshot['seed'] = seed
    exp_id = experiment_id or create_experiment_id(config, seed)
    snapshot['experiment_id'] = exp_id

    snapshot_path = output_dir / f'environment_snapshot_{exp_id}.json'
    with open(snapshot_path, 'w', encoding='utf-8') as f:
        json.dump(snapshot, f, indent=2, ensure_ascii=False, default=str)

    return snapshot_path


def _make_serializable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_make_serializable(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        return f"<ndarray shape={obj.shape} dtype={obj.dtype}>"
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, Path):
        return str(obj)
    else:
        return obj


def configure_threading(num_threads: Optional[int] = None):
    if num_threads is not None:
        threads_str = str(num_threads)
        os.environ['OMP_NUM_THREADS'] = threads_str
        os.environ['MKL_NUM_THREADS'] = threads_str
        os.environ['OPENBLAS_NUM_THREADS'] = threads_str
        os.environ['NUMBA_NUM_THREADS'] = threads_str
