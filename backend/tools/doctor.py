# -*- coding: utf-8 -*-
"""
运行前体检 (doctor)：把失败快速归类为 环境 / 配置 / 数据 / 运行时

研究同学最痛的一点是：跑挂了却不知道该查哪儿。本模块在真正跑实验前做一轮
分层检查，任一层失败都给出明确的**归类标签**和修复建议，使排障方向一目了然：

    [ENV]     依赖缺失 / 版本不符 / Python 过旧      -> 重建环境
    [CONFIG]  配置文件缺失 / 字段非法 / 校验不过      -> 改配置
    [DATA]    输入数据 / 目录不存在 / 结果目录不可写   -> 查数据与路径
    [RUNTIME] import 失败 / 冒烟计算异常             -> 查代码与运行环境

退出码同样按类别编码，便于 CI 与脚本判断（见 Category.exit_code）。
"""

import sys
import importlib
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# 与 requirements.lock 对齐的关键依赖及其最低可接受版本。
# 只做「装没装 / 太旧没」的判断，精确锁定交给 requirements.lock。
_REQUIRED_PACKAGES: Dict[str, Tuple[str, str]] = {
    # import 名: (发行包名, 最低版本)
    "numpy": ("numpy", "1.21.0"),
    "scipy": ("scipy", "1.7.0"),
    "cv2": ("opencv-python", "4.5.0"),
    "PIL": ("Pillow", "8.0.0"),
    "matplotlib": ("matplotlib", "3.4.0"),
    "numba": ("numba", "0.54.0"),
    "yaml": ("PyYAML", "5.4.0"),
}

_MIN_PYTHON = (3, 9)


class Category(str, Enum):
    """失败类别。字符串值直接用作日志标签。"""
    ENV = "ENV"
    CONFIG = "CONFIG"
    DATA = "DATA"
    RUNTIME = "RUNTIME"

    @property
    def exit_code(self) -> int:
        return {
            Category.ENV: 10,
            Category.CONFIG: 20,
            Category.DATA: 30,
            Category.RUNTIME: 40,
        }[self]


class CheckResult:
    """单项检查结果。"""

    def __init__(self, name: str, ok: bool,
                 category: Optional[Category] = None,
                 detail: str = "", hint: str = ""):
        self.name = name
        self.ok = ok
        self.category = category
        self.detail = detail
        self.hint = hint

    def __str__(self) -> str:
        if self.ok:
            return f"  [OK]   {self.name}"
        return (f"  [FAIL] [{self.category.value}] {self.name}\n"
                f"         原因: {self.detail}\n"
                f"         建议: {self.hint}")


def _version_tuple(v: str) -> Tuple[int, ...]:
    parts: List[int] = []
    for chunk in v.split("."):
        num = ""
        for ch in chunk:
            if ch.isdigit():
                num += ch
            else:
                break
        parts.append(int(num) if num else 0)
    return tuple(parts)


def check_python() -> CheckResult:
    cur = sys.version_info[:2]
    if cur < _MIN_PYTHON:
        return CheckResult(
            "Python 版本", False, Category.ENV,
            detail=f"当前 {cur[0]}.{cur[1]}，要求 >= {_MIN_PYTHON[0]}.{_MIN_PYTHON[1]}",
            hint="使用 Docker 镜像或升级到 Python 3.11",
        )
    return CheckResult(f"Python 版本 ({cur[0]}.{cur[1]})", True)


def check_dependencies() -> List[CheckResult]:
    results: List[CheckResult] = []
    try:
        import importlib.metadata as md
    except ImportError:  # pragma: no cover
        md = None

    for import_name, (dist_name, min_ver) in _REQUIRED_PACKAGES.items():
        try:
            importlib.import_module(import_name)
        except ImportError:
            results.append(CheckResult(
                f"依赖 {dist_name}", False, Category.ENV,
                detail=f"无法 import {import_name}",
                hint="运行 `pip install -r requirements.lock` 重建环境",
            ))
            continue

        if md is not None:
            try:
                installed = md.version(dist_name)
                if _version_tuple(installed) < _version_tuple(min_ver):
                    results.append(CheckResult(
                        f"依赖 {dist_name}", False, Category.ENV,
                        detail=f"版本 {installed} 低于最低要求 {min_ver}",
                        hint="运行 `pip install -r requirements.lock` 对齐版本",
                    ))
                    continue
                results.append(CheckResult(f"依赖 {dist_name} ({installed})", True))
                continue
            except md.PackageNotFoundError:
                pass
        results.append(CheckResult(f"依赖 {dist_name}", True))
    return results


def check_config(config_path: Optional[Path]) -> CheckResult:
    if config_path is None:
        return CheckResult("配置文件 (未指定，使用内置默认)", True)

    config_path = Path(config_path)
    if not config_path.exists():
        return CheckResult(
            "配置文件", False, Category.CONFIG,
            detail=f"文件不存在: {config_path}",
            hint="确认路径，或参考 backend/config/default_config.yaml",
        )
    try:
        from utils.config import load_config, validate_config
        cfg = load_config(config_path)
    except Exception as exc:  # noqa: BLE001 - 需捕获任意解析错误并归类
        return CheckResult(
            "配置文件", False, Category.CONFIG,
            detail=f"解析失败: {exc}",
            hint="检查 YAML/JSON 语法是否正确",
        )
    if not validate_config(cfg):
        return CheckResult(
            "配置文件", False, Category.CONFIG,
            detail="validate_config 未通过（字段缺失或取值非法）",
            hint="对照 default_config.yaml 检查 optical_system / optimization 字段",
        )
    return CheckResult(f"配置文件 ({config_path.name})", True)


def check_output_dir(output_dir: Path) -> CheckResult:
    output_dir = Path(output_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        probe = output_dir / ".doctor_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        return CheckResult(
            "结果输出目录", False, Category.DATA,
            detail=f"无法写入 {output_dir}: {exc}",
            hint="检查目录权限，或换一个 --output 路径",
        )
    return CheckResult(f"结果输出目录 ({output_dir})", True)


def check_data_path(data_path: Optional[Path]) -> CheckResult:
    if data_path is None:
        return CheckResult("输入数据 (示例使用合成图案，无需外部数据)", True)
    data_path = Path(data_path)
    if not data_path.exists():
        return CheckResult(
            "输入数据", False, Category.DATA,
            detail=f"路径不存在: {data_path}",
            hint="确认数据已就位，或修正 --data 路径",
        )
    return CheckResult(f"输入数据 ({data_path})", True)


def check_smoke() -> CheckResult:
    """
    冒烟测试：跑一次极小规模的成像+误差计算，验证核心链路可用。

    只调用现有 API，不改动其行为；任何异常都归类为 RUNTIME。
    """
    try:
        import numpy as np
        from core.imaging import OpticalSystem, PartialCoherentImaging
        from core.metrics import mse

        optics = OpticalSystem()
        model = PartialCoherentImaging(optics, (16, 16))
        mask = np.zeros((16, 16), dtype=np.float64)
        mask[4:12, 4:12] = 1.0
        image = model.compute_aerial_image(mask)
        _ = mse(image, mask)
    except Exception as exc:  # noqa: BLE001 - 冒烟阶段需归类任意异常
        return CheckResult(
            "核心链路冒烟测试", False, Category.RUNTIME,
            detail=f"{type(exc).__name__}: {exc}",
            hint="核心计算异常，检查代码改动或用 Docker 复现干净环境",
        )
    return CheckResult("核心链路冒烟测试", True)


def run_diagnostics(*,
                    config_path: Optional[Path] = None,
                    output_dir: Path = Path("results"),
                    data_path: Optional[Path] = None,
                    smoke: bool = True,
                    reporter: Callable[[str], None] = print) -> Tuple[bool, Optional[Category]]:
    """
    执行完整体检，按 环境 -> 配置 -> 数据 -> 运行时 的顺序分层检查。

    Returns:
        (是否全部通过, 首个失败的类别)。全部通过时类别为 None。
    """
    results: List[CheckResult] = []
    results.append(check_python())
    results.extend(check_dependencies())
    results.append(check_config(config_path))
    results.append(check_data_path(data_path))
    results.append(check_output_dir(output_dir))
    if smoke:
        results.append(check_smoke())

    reporter("=" * 60)
    reporter("运行前体检 (doctor)")
    reporter("=" * 60)

    first_failure: Optional[Category] = None
    for r in results:
        reporter(str(r))
        if not r.ok and first_failure is None:
            first_failure = r.category

    reporter("-" * 60)
    if first_failure is None:
        reporter("体检通过：环境 / 配置 / 数据 / 运行时 均正常")
    else:
        reporter(f"体检未通过：首个问题类别 = [{first_failure.value}]，"
                 f"请优先按上方该项的建议排查")
    reporter("=" * 60)

    return first_failure is None, first_failure
