# -*- coding: utf-8 -*-
"""
环境检查模块：运行前诊断，快速定位失败原因

该模块在实验/基准测试运行前自动执行检查，将问题分类为三类异常：
- EnvironmentError: Python版本、依赖包、系统库问题
- ConfigError: 配置文件缺失、参数非法、输出目录问题
- DataError: 输入数据文件缺失、格式错误、维度不匹配

所有检查失败时都会抛出带有明确分类和修复建议的异常，
CLI 层捕获后以统一格式输出到 stderr。
"""

import sys
import os
import platform
import importlib
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class CheckCategory(Enum):
    ENVIRONMENT = "ENVIRONMENT"
    CONFIG = "CONFIG"
    DATA = "DATA"


@dataclass
class CheckResult:
    category: CheckCategory
    passed: bool
    message: str
    suggestion: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


from utils.errors import EnvironmentError, ConfigError, DataError  # noqa: E402

EXPECTED_PACKAGES = {
    'numpy': ('1.24.0', '2.0.0'),
    'scipy': ('1.10.0', '2.0.0'),
    'cv2': ('4.7.0', '5.0.0'),
    'PIL': ('9.4.0', '11.0.0'),
    'matplotlib': ('3.6.0', '4.0.0'),
    'numba': ('0.58.0', '0.61.0'),
    'yaml': ('6.0', '7.0'),
    'pytest': ('7.2.0', '9.0'),
}

PACKAGE_PIP_NAME = {
    'cv2': 'opencv-python-headless',
    'PIL': 'Pillow',
    'yaml': 'PyYAML',
}


def _parse_version(version_str: str) -> Tuple[int, ...]:
    parts = []
    for p in version_str.split('.'):
        try:
            parts.append(int(p))
        except ValueError:
            break
    return tuple(parts)


def _version_in_range(actual: str, min_ver: str, max_ver: str) -> bool:
    actual_parts = _parse_version(actual)
    min_parts = _parse_version(min_ver)
    max_parts = _parse_version(max_ver)
    return min_parts <= actual_parts < max_parts


def check_python_version(min_version: Tuple[int, int] = (3, 9),
                         max_version: Tuple[int, int] = (3, 13)) -> CheckResult:
    actual = sys.version_info[:2]
    passed = min_version <= actual <= max_version
    return CheckResult(
        category=CheckCategory.ENVIRONMENT,
        passed=passed,
        message=f"Python 版本: {platform.python_version()}",
        suggestion=(f"需要 Python {min_version[0]}.{min_version[1]} ~ {max_version[0]}.{max_version[1]}，"
                    f"当前版本 {platform.python_version()} 不兼容") if not passed else "",
        details={'version': platform.python_version(), 'executable': sys.executable}
    )


def check_packages() -> List[CheckResult]:
    results = []
    for pkg_name, (min_ver, max_ver) in EXPECTED_PACKAGES.items():
        pip_name = PACKAGE_PIP_NAME.get(pkg_name, pkg_name)
        try:
            mod = importlib.import_module(pkg_name)
            actual_ver = getattr(mod, '__version__', 'unknown')
            if actual_ver == 'unknown':
                try:
                    from importlib.metadata import version
                    actual_ver = version(pip_name)
                except Exception:
                    pass

            if actual_ver != 'unknown' and not _version_in_range(actual_ver, min_ver, max_ver):
                results.append(CheckResult(
                    category=CheckCategory.ENVIRONMENT,
                    passed=False,
                    message=f"{pip_name} 版本 {actual_ver} 不在推荐范围 [{min_ver}, {max_ver})",
                    suggestion=(f"运行 pip install '{pip_name}>={min_ver},<{max_ver}' "
                                f"或使用 pip install -r requirements-lock.txt 安装精确版本"),
                    details={'package': pip_name, 'actual': actual_ver, 'min': min_ver, 'max': max_ver}
                ))
            else:
                results.append(CheckResult(
                    category=CheckCategory.ENVIRONMENT,
                    passed=True,
                    message=f"{pip_name} 版本: {actual_ver}",
                    details={'package': pip_name, 'actual': actual_ver}
                ))
        except ImportError:
            results.append(CheckResult(
                category=CheckCategory.ENVIRONMENT,
                passed=False,
                message=f"缺少依赖包: {pip_name}",
                suggestion=f"运行 pip install {pip_name} 或 pip install -r requirements.txt",
                details={'package': pip_name}
            ))
    return results


def check_numba_jit() -> CheckResult:
    try:
        from numba import jit

        @jit(nopython=True, cache=True)
        def _test_jit(x):
            return x + 1.0

        result = _test_jit(np.array([1.0, 2.0]))
        passed = np.allclose(result, [2.0, 3.0])
        return CheckResult(
            category=CheckCategory.ENVIRONMENT,
            passed=passed,
            message="Numba JIT 编译测试通过",
            suggestion="Numba JIT 不可用，性能将大幅下降。请检查 llvmlite 安装和系统兼容性。" if not passed else "",
            details={'numba_available': True, 'jit_works': passed}
        )
    except Exception as e:
        return CheckResult(
            category=CheckCategory.ENVIRONMENT,
            passed=False,
            message=f"Numba JIT 测试失败: {e}",
            suggestion="重装 numba 和 llvmlite：pip install --force-reinstall numba llvmlite",
            details={'error': str(e)}
        )


def check_system_libs() -> List[CheckResult]:
    results = []
    try:
        import cv2
        img = np.zeros((10, 10), dtype=np.uint8)
        _ = cv2.resize(img, (20, 20))
        results.append(CheckResult(
            category=CheckCategory.ENVIRONMENT,
            passed=True,
            message="OpenCV 运行时库可用",
        ))
    except Exception as e:
        results.append(CheckResult(
            category=CheckCategory.ENVIRONMENT,
            passed=False,
            message=f"OpenCV 运行时库不可用: {e}",
            suggestion="在 Linux 上: apt-get install libgl1 libglib2.0-0；在 macOS 上: brew install opencv"
        ))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3])
        plt.close(fig)
        results.append(CheckResult(
            category=CheckCategory.ENVIRONMENT,
            passed=True,
            message="Matplotlib 后端可用",
        ))
    except Exception as e:
        results.append(CheckResult(
            category=CheckCategory.ENVIRONMENT,
            passed=False,
            message=f"Matplotlib 后端异常: {e}",
            suggestion="设置 MPLBACKEND=Agg 环境变量或检查 matplotlib 安装"
        ))

    return results


def check_config_file(config_path: Path) -> CheckResult:
    """
    检查配置文件是否存在、可解析、且参数合法。
    任何问题都归类为 CONFIG 类别。
    """
    from utils.config import load_config as _load_config, validate_config as _validate_config

    if not config_path.exists():
        return CheckResult(
            category=CheckCategory.CONFIG,
            passed=False,
            message=f"配置文件不存在: {config_path}",
            suggestion=(
                f"请提供配置文件路径。内置配置:\n"
                f"  config/dev_config.yaml        - 开发模式\n"
                f"  config/experiment_config.yaml  - 实验模式\n"
                f"  config/benchmark_config.yaml   - 基准测试\n"
                f"  config/default_config.yaml     - 默认参数"
            ),
            details={'path': str(config_path)}
        )

    if config_path.suffix.lower() not in ('.yaml', '.yml', '.json'):
        return CheckResult(
            category=CheckCategory.CONFIG,
            passed=False,
            message=f"不支持的配置文件格式: {config_path.suffix}",
            suggestion="请使用 .yaml/.yml 或 .json 格式的配置文件",
            details={'path': str(config_path), 'suffix': config_path.suffix}
        )

    try:
        config = _load_config(config_path)
    except ConfigError:
        raise
    except Exception as e:
        return CheckResult(
            category=CheckCategory.CONFIG,
            passed=False,
            message=f"配置文件解析失败: {e}",
            suggestion="检查 YAML/JSON 语法是否正确",
            details={'path': str(config_path), 'error': str(e)}
        )

    try:
        _validate_config(config, raise_on_error=True)
    except ConfigError as e:
        return CheckResult(
            category=CheckCategory.CONFIG,
            passed=False,
            message=str(e),
            suggestion=e.suggestion,
            details={'path': str(config_path)}
        )

    return CheckResult(
        category=CheckCategory.CONFIG,
        passed=True,
        message=f"配置文件验证通过: {config_path}",
        details={'path': str(config_path), 'sections': list(config.keys())}
    )


def check_output_dir(output_dir: Path) -> CheckResult:
    """
    检查输出目录是否可以创建和写入。
    归类为 CONFIG 类别（因为路径来自配置）。
    """
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        test_file = output_dir / '.write_test'
        test_file.write_text('test')
        test_file.unlink()
        return CheckResult(
            category=CheckCategory.CONFIG,
            passed=True,
            message=f"输出目录可写: {output_dir.resolve()}",
            details={'path': str(output_dir.resolve())}
        )
    except PermissionError as e:
        return CheckResult(
            category=CheckCategory.CONFIG,
            passed=False,
            message=f"输出目录权限不足: {output_dir} - {e}",
            suggestion=f"请修改 output.save_dir 配置到有权限的路径，或执行: chmod -R u+w {output_dir.parent}",
            details={'path': str(output_dir), 'error': str(e)}
        )
    except OSError as e:
        return CheckResult(
            category=CheckCategory.CONFIG,
            passed=False,
            message=f"输出目录创建失败: {output_dir} - {e}",
            suggestion="请检查路径是否合法、磁盘空间是否充足，或更换 output.save_dir 配置",
            details={'path': str(output_dir), 'error': str(e)}
        )


def check_seed_config(seed: Optional[int], mode: str = 'experiment') -> CheckResult:
    """
    检查随机种子设置。实验模式未设种子时给出警告。
    """
    if seed is None and mode == 'experiment':
        return CheckResult(
            category=CheckCategory.CONFIG,
            passed=True,
            message="未设置随机种子（实验模式下结果不可复现）",
            suggestion="建议设置 optimization.random_seed 或使用 --seed N 参数以确保结果可复现",
            details={'seed': None, 'mode': mode}
        )
    if seed is not None:
        return CheckResult(
            category=CheckCategory.CONFIG,
            passed=True,
            message=f"随机种子已设置: {seed}",
            details={'seed': seed}
        )
    return CheckResult(
        category=CheckCategory.CONFIG,
        passed=True,
        message="随机种子未设置（开发模式下正常）",
        details={'seed': None, 'mode': mode}
    )


def check_data_file(data_path: Path) -> CheckResult:
    if not data_path.exists():
        return CheckResult(
            category=CheckCategory.DATA,
            passed=False,
            message=f"数据文件不存在: {data_path}",
            suggestion="请检查数据文件路径是否正确",
            details={'path': str(data_path)}
        )

    if data_path.stat().st_size == 0:
        return CheckResult(
            category=CheckCategory.DATA,
            passed=False,
            message=f"数据文件为空: {data_path}",
            suggestion="文件可能损坏，请重新生成或下载",
            details={'path': str(data_path)}
        )

    suffix = data_path.suffix.lower()
    supported = {'.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp', '.npy', '.npz', '.csv'}
    if suffix not in supported:
        return CheckResult(
            category=CheckCategory.DATA,
            passed=False,
            message=f"不支持的数据格式: {suffix}",
            suggestion=f"支持的格式: {', '.join(sorted(supported))}",
            details={'path': str(data_path), 'suffix': suffix}
        )

    return CheckResult(
        category=CheckCategory.DATA,
        passed=True,
        message=f"数据文件检查通过: {data_path}",
        details={'path': str(data_path), 'size_bytes': data_path.stat().st_size}
    )


def check_array_shape(array: np.ndarray, expected_ndim: int = 2,
                      name: str = "array") -> CheckResult:
    if array.ndim != expected_ndim:
        return CheckResult(
            category=CheckCategory.DATA,
            passed=False,
            message=f"{name} 维度错误: 期望 {expected_ndim}D, 实际 {array.ndim}D, shape={array.shape}",
            suggestion="检查输入数据维度是否正确（掩模/目标图像应为2D数组）",
            details={'name': name, 'expected_ndim': expected_ndim, 'actual_shape': array.shape}
        )

    if array.size == 0:
        return CheckResult(
            category=CheckCategory.DATA,
            passed=False,
            message=f"{name} 为空数组",
            suggestion="输入数据不应为空",
            details={'name': name, 'shape': array.shape}
        )

    return CheckResult(
        category=CheckCategory.DATA,
        passed=True,
        message=f"{name} 形状检查通过: {array.shape}",
        details={'name': name, 'shape': array.shape, 'dtype': str(array.dtype)}
    )


def run_all_checks(config_path: Optional[Path] = None,
                   output_dir: Optional[Path] = None,
                   data_paths: Optional[List[Path]] = None,
                   seed: Optional[int] = None,
                   mode: str = 'experiment',
                   verbose: bool = True) -> Dict[str, Any]:
    all_results: List[CheckResult] = []

    if verbose:
        print("=" * 60)
        print("环境与配置诊断")
        print("=" * 60)

    all_results.append(check_python_version())
    all_results.extend(check_packages())
    all_results.append(check_numba_jit())
    all_results.extend(check_system_libs())

    if config_path is not None:
        all_results.append(check_config_file(config_path))

    if output_dir is not None:
        all_results.append(check_output_dir(output_dir))

    all_results.append(check_seed_config(seed, mode))

    if data_paths:
        for dp in data_paths:
            all_results.append(check_data_file(dp))

    failed = [r for r in all_results if not r.passed]
    passed = [r for r in all_results if r.passed]

    if verbose:
        for r in all_results:
            symbol = "PASS" if r.passed else "FAIL"
            print(f"  [{symbol}] [{r.category.value}] {r.message}")
            if not r.passed and r.suggestion:
                print(f"         -> {r.suggestion}")

        print("-" * 60)
        print(f"通过: {len(passed)}/{len(all_results)}", end="")
        if failed:
            env_fails = [f for f in failed if f.category == CheckCategory.ENVIRONMENT]
            cfg_fails = [f for f in failed if f.category == CheckCategory.CONFIG]
            data_fails = [f for f in failed if f.category == CheckCategory.DATA]
            print(f" | 失败分类: ENV={len(env_fails)} CONFIG={len(cfg_fails)} DATA={len(data_fails)}")
        else:
            print(" | 所有检查通过")
        print("=" * 60)

    if failed:
        env_fails = [f for f in failed if f.category == CheckCategory.ENVIRONMENT]
        cfg_fails = [f for f in failed if f.category == CheckCategory.CONFIG]
        data_fails = [f for f in failed if f.category == CheckCategory.DATA]

        if env_fails:
            raise EnvironmentError(
                f"环境检查失败 ({len(env_fails)} 项):\n" +
                "\n".join(f"  - {f.message}" for f in env_fails),
                suggestion='\n'.join(f.suggestion for f in env_fails if f.suggestion)
            )
        if cfg_fails:
            raise ConfigError(
                f"配置检查失败 ({len(cfg_fails)} 项):\n" +
                "\n".join(f"  - {f.message}" for f in cfg_fails),
                suggestion='\n'.join(f.suggestion for f in cfg_fails if f.suggestion)
            )
        if data_fails:
            raise DataError(
                f"数据检查失败 ({len(data_fails)} 项):\n" +
                "\n".join(f"  - {f.message}" for f in data_fails),
                suggestion='\n'.join(f.suggestion for f in data_fails if f.suggestion)
            )

    return {
        'passed': len(passed),
        'failed': len(failed),
        'results': all_results
    }


def print_diagnostic_summary():
    print("\n" + "=" * 60)
    print("系统信息")
    print("=" * 60)
    print(f"  OS:           {platform.system()} {platform.release()}")
    print(f"  Architecture: {platform.machine()}")
    print(f"  Python:       {platform.python_version()} ({sys.executable})")
    print(f"  NumPy:        {np.__version__}")
    try:
        import scipy
        print(f"  SciPy:        {scipy.__version__}")
    except ImportError:
        pass
    try:
        import numba
        print(f"  Numba:        {numba.__version__}")
    except ImportError:
        pass
    print(f"  CPU Cores:    {os.cpu_count()}")
    print("=" * 60 + "\n")
