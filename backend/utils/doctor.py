# -*- coding: utf-8 -*-
"""
环境自检模块：运行前检查 Python 版本、依赖、配置、数据目录等

三类问题分类：
- 运行环境：Python 版本（精确匹配 .python-version）、依赖版本、Numba JIT、模块导入
- 配置：YAML 解析、字段合法性
- 数据：输出目录可写、数据目录存在、输入 mask/target 文件可加载且格式正确

被 dev / experiment / benchmark 三个入口在真正执行前调用，
传入当前参数解析后的 config dict、output_dir、data_dir，
确保换机后第一时间给出分类报错，而不是裸异常栈。
"""

import sys
import os
import platform
import importlib
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
PYTHON_VERSION_FILE = PROJECT_ROOT / '.python-version'

EXPECTED_VERSIONS = {
    'numpy': '1.26.4',
    'scipy': '1.11.4',
    'cv2': '4.9.0',
    'PIL': '10.2.0',
    'matplotlib': '3.8.3',
    'numba': '0.59.1',
    'yaml': '6.0.1',
    'pytest': '7.4.4',
    'colorlog': '6.8.2',
}

VALID_PATTERN_TYPES = {'rectangle', 'circle', 'line', 'checkerboard', 'random'}
VALID_OPTIMIZERS = {'gradient_descent', 'bfgs', 'newton', 'genetic', 'pso', 'rl'}
VALID_METRICS = {'mse', 'mae', 'ssim'}
VALID_IMAGE_FORMATS = {'png', 'tiff', 'jpg', 'jpeg'}
VALID_LOG_LEVELS = {'DEBUG', 'INFO', 'WARNING', 'ERROR'}

CATEGORY_ENV = '运行环境'
CATEGORY_CONFIG = '配置'
CATEGORY_DATA = '数据'

MASK_FILENAMES = ['mask.npy', 'mask.png', 'mask.tiff']
TARGET_FILENAMES = ['target.npy', 'target.png', 'target.tiff']


def _read_required_python_version() -> str:
    if PYTHON_VERSION_FILE.exists():
        return PYTHON_VERSION_FILE.read_text().strip()
    return '3.11.8'


REQUIRED_PYTHON = _read_required_python_version()


class PreflightError(Exception):
    """前置自检失败异常，携带分类信息。"""

    def __init__(self, message: str, category: str = CATEGORY_ENV,
                 failures: Optional[List['CheckResult']] = None):
        super().__init__(message)
        self.message = message
        self.category = category
        self.failures = failures or []

    def format_report(self) -> str:
        lines = [f"\n[{self.category}] {self.message}"]
        for f in self.failures:
            lines.append(f"  [FAIL] {f.name}: {f.message}")
            if f.fix_hint:
                lines.append(f"         -> {f.fix_hint}")
        return "\n".join(lines)


@dataclass
class CheckResult:
    name: str
    passed: bool
    category: str
    message: str
    fix_hint: Optional[str] = None


@dataclass
class DoctorReport:
    results: List[CheckResult] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def failures(self) -> List[CheckResult]:
        return [r for r in self.results if not r.passed]

    def failures_by_category(self) -> Dict[str, List[CheckResult]]:
        cats: Dict[str, List[CheckResult]] = {}
        for r in self.failures:
            cats.setdefault(r.category, []).append(r)
        return cats

    def add(self, result: CheckResult):
        self.results.append(result)

    def summary(self) -> str:
        lines = []
        lines.append("=" * 60)
        lines.append("环境自检报告")
        lines.append("=" * 60)

        categories = {}
        for r in self.results:
            categories.setdefault(r.category, []).append(r)

        cat_order = [CATEGORY_ENV, CATEGORY_CONFIG, CATEGORY_DATA, '依赖包', '模块导入']
        for cat in cat_order:
            if cat not in categories:
                continue
            items = categories[cat]
            lines.append(f"\n[{cat}]")
            for r in items:
                icon = "PASS" if r.passed else "FAIL"
                lines.append(f"  [{icon}] {r.name}: {r.message}")
                if not r.passed and r.fix_hint:
                    lines.append(f"         -> {r.fix_hint}")

        for cat in categories:
            if cat in cat_order:
                continue
            lines.append(f"\n[{cat}]")
            for r in categories[cat]:
                icon = "PASS" if r.passed else "FAIL"
                lines.append(f"  [{icon}] {r.name}: {r.message}")

        lines.append("\n" + "=" * 60)
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        lines.append(f"总计: {passed}/{total} 项通过")
        if self.all_passed:
            lines.append("状态: 环境正常，可以运行实验")
        else:
            cats = self.failures_by_category()
            lines.append(f"状态: {len(self.failures)} 项未通过，涉及: {', '.join(cats.keys())}")
        lines.append("=" * 60)
        return "\n".join(lines)


def _parse_version(v: str) -> Tuple[int, ...]:
    parts = []
    for p in v.split('.'):
        try:
            parts.append(int(''.join(c for c in p if c.isdigit())))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def check_python_version(report: DoctorReport):
    cur = sys.version_info[:3]
    cur_str = f"{cur[0]}.{cur[1]}.{cur[2]}"
    req_parts = _parse_version(REQUIRED_PYTHON)
    cur_parts = cur[:len(req_parts)]
    ok = cur_parts == req_parts
    report.add(CheckResult(
        name="Python 版本",
        passed=ok,
        category=CATEGORY_ENV,
        message=f"当前 {cur_str}，要求精确匹配 {REQUIRED_PYTHON}（来自 .python-version）",
        fix_hint=(
            f"运行 bash scripts/setup.sh 自动创建 {REQUIRED_PYTHON} 虚拟环境；"
            f"或手动安装: pyenv install {REQUIRED_PYTHON}"
        )
    ))


def check_venv_active(report: DoctorReport):
    in_venv = sys.prefix != getattr(sys, 'base_prefix', sys.prefix)
    venv_path = os.environ.get('VIRTUAL_ENV', '')
    if in_venv and venv_path:
        report.add(CheckResult(
            name="虚拟环境",
            passed=True,
            category=CATEGORY_ENV,
            message=f"已激活 venv: {venv_path}"
        ))
    else:
        report.add(CheckResult(
            name="虚拟环境",
            passed=False,
            category=CATEGORY_ENV,
            message="未检测到激活的虚拟环境，可能使用系统 Python",
            fix_hint="运行 source .venv/bin/activate 后再执行，或运行 bash scripts/setup.sh 创建环境"
        ))


def check_package_version(pkg_name: str, import_name: str, expected: str,
                          report: DoctorReport):
    try:
        mod = importlib.import_module(import_name)
        ver = getattr(mod, '__version__', 'unknown')
        ver_parts = _parse_version(ver)
        exp_parts = _parse_version(expected)
        ok = ver_parts[:len(exp_parts)] == exp_parts[:len(exp_parts)]
        report.add(CheckResult(
            name=f"包: {pkg_name}",
            passed=ok,
            category='依赖包',
            message=f"{pkg_name}=={ver}（期望 {expected}）",
            fix_hint=f"运行 pip install {pkg_name}=={expected}"
        ))
    except ImportError:
        report.add(CheckResult(
            name=f"包: {pkg_name}",
            passed=False,
            category='依赖包',
            message=f"{pkg_name} 未安装",
            fix_hint=f"运行 pip install {pkg_name}=={expected}"
        ))


def check_all_packages(report: DoctorReport):
    for pkg, imp in [
        ('numpy', 'numpy'),
        ('scipy', 'scipy'),
        ('opencv-python-headless', 'cv2'),
        ('Pillow', 'PIL'),
        ('matplotlib', 'matplotlib'),
        ('numba', 'numba'),
        ('PyYAML', 'yaml'),
        ('pytest', 'pytest'),
        ('colorlog', 'colorlog'),
    ]:
        expected = EXPECTED_VERSIONS.get(imp, EXPECTED_VERSIONS.get(pkg, ''))
        check_package_version(pkg, imp, expected, report)


def check_numba_jit(report: DoctorReport):
    try:
        from numba import jit

        @jit(nopython=True, cache=True)
        def _test(x):
            return x + 1.0

        result = float(_test(np.array([1.0]))[0])
        ok = abs(result - 2.0) < 1e-10
        report.add(CheckResult(
            name="Numba JIT",
            passed=ok,
            category=CATEGORY_ENV,
            message="JIT 编译可用" if ok else "JIT 返回异常结果",
            fix_hint="检查 numba 与 numpy 版本兼容性，或设置 NUMBA_DISABLE_JIT=1 降级运行"
        ))
    except Exception as e:
        report.add(CheckResult(
            name="Numba JIT",
            passed=False,
            category=CATEGORY_ENV,
            message=f"JIT 编译失败: {e}",
            fix_hint="尝试重新安装 numba 或检查 llvmlite 版本"
        ))


def check_core_imports(report: DoctorReport):
    modules = [
        ('core.imaging', '光学成像'),
        ('core.fft', 'FFT'),
        ('core.metrics', '误差评估'),
        ('algorithms.optimizer', '基础优化器'),
        ('algorithms.advanced_optimizer', '进阶优化器'),
        ('algorithms.mask_optimizer', '掩模优化器'),
        ('utils.config', '配置管理'),
        ('utils.data_io', '数据 IO'),
        ('utils.logger', '日志'),
    ]
    for mod_name, desc in modules:
        try:
            importlib.import_module(mod_name)
            report.add(CheckResult(
                name=f"导入: {desc}",
                passed=True,
                category='模块导入',
                message=f"{mod_name} OK"
            ))
        except Exception as e:
            report.add(CheckResult(
                name=f"导入: {desc}",
                passed=False,
                category='模块导入',
                message=f"{mod_name} 失败: {e}",
                fix_hint="检查依赖是否完整安装，或查看模块语法错误"
            ))


def check_config_file(config_path: Optional[Path], report: DoctorReport):
    if config_path is None:
        return

    config_path = Path(config_path)
    if not config_path.exists():
        report.add(CheckResult(
            name="配置文件存在性",
            passed=False,
            category=CATEGORY_CONFIG,
            message=f"文件不存在: {config_path}",
            fix_hint="检查 --config 路径是否正确"
        ))
        return None

    try:
        import yaml
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        if not isinstance(cfg, dict):
            raise ValueError("内容不是字典格式")
        report.add(CheckResult(
            name="配置文件解析",
            passed=True,
            category=CATEGORY_CONFIG,
            message=f"解析成功: {config_path.name}"
        ))
        return cfg
    except Exception as e:
        report.add(CheckResult(
            name="配置文件解析",
            passed=False,
            category=CATEGORY_CONFIG,
            message=f"解析失败: {e}",
            fix_hint="检查 YAML 语法（缩进、冒号后空格）"
        ))
        return None


def check_resolved_config(config: Optional[Dict[str, Any]], report: DoctorReport):
    if config is None:
        report.add(CheckResult(
            name="配置内容",
            passed=True,
            category=CATEGORY_CONFIG,
            message="使用内置默认参数"
        ))
        return

    errors: List[str] = []

    optics = config.get('optical_system', {})
    if not isinstance(optics, dict):
        errors.append("optical_system 必须是字典")
    else:
        wl = optics.get('wavelength', 0)
        if not isinstance(wl, (int, float)) or wl <= 0:
            errors.append(f"optical_system.wavelength 必须为正数，当前: {wl}")
        na = optics.get('na', 0)
        if not isinstance(na, (int, float)) or not (0 < na <= 2):
            errors.append(f"optical_system.na 必须在 (0, 2]，当前: {na}")
        sigma = optics.get('sigma', 0)
        if not isinstance(sigma, (int, float)) or not (0 <= sigma <= 1):
            errors.append(f"optical_system.sigma 必须在 [0, 1]，当前: {sigma}")

    opt = config.get('optimization', {})
    if not isinstance(opt, dict):
        errors.append("optimization 必须是字典")
    else:
        max_iter = opt.get('max_iter', 0)
        if not isinstance(max_iter, int) or max_iter <= 0:
            errors.append(f"optimization.max_iter 必须为正整数，当前: {max_iter}")
        lr = opt.get('learning_rate', 0)
        if not isinstance(lr, (int, float)) or lr <= 0:
            errors.append(f"optimization.learning_rate 必须为正数，当前: {lr}")
        opt_type = str(opt.get('optimizer_type', '')).lower()
        if opt_type and opt_type not in VALID_OPTIMIZERS:
            errors.append(f"optimization.optimizer_type '{opt_type}' 非法，可选: {sorted(VALID_OPTIMIZERS)}")
        metric = str(opt.get('metric', '')).lower()
        if metric and metric not in VALID_METRICS:
            errors.append(f"optimization.metric '{metric}' 非法，可选: {sorted(VALID_METRICS)}")
        bounds = opt.get('bounds', None)
        if bounds is not None:
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                errors.append("optimization.bounds 必须为 [min, max]")
            elif bounds[0] >= bounds[1]:
                errors.append(f"optimization.bounds 下界<上界，当前: {bounds}")

    img = config.get('image', None)
    if img is not None:
        if not isinstance(img, dict):
            errors.append("image 必须是字典")
        else:
            size = img.get('size', None)
            if size is not None:
                if isinstance(size, int):
                    if size <= 0:
                        errors.append(f"image.size 必须为正整数，当前: {size}")
                elif isinstance(size, (list, tuple)):
                    if len(size) != 2 or any((not isinstance(s, int) or s <= 0) for s in size):
                        errors.append(f"image.size 必须为正整数或 (H,W)，当前: {size}")
                else:
                    errors.append(f"image.size 类型非法: {type(size).__name__}")
            ptype = img.get('pattern_type', None)
            if ptype is not None and ptype not in VALID_PATTERN_TYPES:
                errors.append(f"image.pattern_type '{ptype}' 非法，可选: {sorted(VALID_PATTERN_TYPES)}")

    out = config.get('output', {})
    if isinstance(out, dict):
        img_fmt = out.get('image_format', None)
        if img_fmt is not None and img_fmt not in VALID_IMAGE_FORMATS:
            errors.append(f"output.image_format '{img_fmt}' 非法，可选: {sorted(VALID_IMAGE_FORMATS)}")
        log_level = out.get('log_level', None)
        if log_level is not None and str(log_level).upper() not in VALID_LOG_LEVELS:
            errors.append(f"output.log_level '{log_level}' 非法，可选: {sorted(VALID_LOG_LEVELS)}")

    bench = config.get('benchmark', None)
    if bench is not None:
        if not isinstance(bench, dict):
            errors.append("benchmark 必须是字典")
        else:
            for key in ('warmup_runs', 'n_runs'):
                val = bench.get(key, None)
                if val is not None and (not isinstance(val, int) or val < 0):
                    errors.append(f"benchmark.{key} 必须为非负整数，当前: {val}")
            sizes = bench.get('sizes', None)
            if sizes is not None:
                if not isinstance(sizes, list) or not all(isinstance(s, int) and s > 0 for s in sizes):
                    errors.append(f"benchmark.sizes 必须为正整数列表，当前: {sizes}")

    if errors:
        report.add(CheckResult(
            name="配置字段校验",
            passed=False,
            category=CATEGORY_CONFIG,
            message="; ".join(errors),
            fix_hint="对照 default_config.yaml 修正上述字段"
        ))
    else:
        report.add(CheckResult(
            name="配置字段校验",
            passed=True,
            category=CATEGORY_CONFIG,
            message="所有字段合法"
        ))


def _find_data_file(data_dir: Path, candidates: List[str]) -> Optional[Path]:
    for name in candidates:
        p = data_dir / name
        if p.exists():
            return p
    return None


def _try_load_array(filepath: Path) -> Optional[np.ndarray]:
    try:
        if filepath.suffix == '.npy':
            return np.load(filepath)
        else:
            from utils.data_io import load_image
            return load_image(filepath, grayscale=True, normalize=True)
    except Exception:
        return None


def check_data_files(data_dir: Optional[Path], report: DoctorReport):
    if data_dir is None:
        return

    data_dir = Path(data_dir)
    if not data_dir.exists() or not data_dir.is_dir():
        report.add(CheckResult(
            name="数据目录",
            passed=False,
            category=CATEGORY_DATA,
            message=f"目录不存在或不是目录: {data_dir}",
            fix_hint="检查 --data-dir 路径，或创建目录并放入 mask.npy/target.npy"
        ))
        return

    report.add(CheckResult(
        name="数据目录",
        passed=True,
        category=CATEGORY_DATA,
        message=f"目录存在: {data_dir}"
    ))

    mask_file = _find_data_file(data_dir, MASK_FILENAMES)
    if mask_file is None:
        report.add(CheckResult(
            name="输入掩模文件",
            passed=False,
            category=CATEGORY_DATA,
            message=f"未找到掩模文件，期望: {', '.join(MASK_FILENAMES)} 之一",
            fix_hint=f"将初始掩模放入 {data_dir}/mask.npy（或 .png/.tiff）"
        ))
    else:
        arr = _try_load_array(mask_file)
        if arr is None:
            report.add(CheckResult(
                name="输入掩模文件",
                passed=False,
                category=CATEGORY_DATA,
                message=f"文件存在但无法加载: {mask_file.name}",
                fix_hint="检查文件是否损坏，.npy 需为 numpy 保存的 2D 数组"
            ))
        elif arr.ndim != 2:
            report.add(CheckResult(
                name="输入掩模文件",
                passed=False,
                category=CATEGORY_DATA,
                message=f"掩模维度={arr.ndim}，要求 2D 数组，shape={arr.shape}",
                fix_hint="提供 2D 灰度掩模数组 (H, W)"
            ))
        else:
            report.add(CheckResult(
                name="输入掩模文件",
                passed=True,
                category=CATEGORY_DATA,
                message=f"{mask_file.name} shape={arr.shape} dtype={arr.dtype}"
            ))

    target_file = _find_data_file(data_dir, TARGET_FILENAMES)
    if target_file is None:
        report.add(CheckResult(
            name="目标图案文件",
            passed=False,
            category=CATEGORY_DATA,
            message=f"未找到目标文件，期望: {', '.join(TARGET_FILENAMES)} 之一",
            fix_hint=f"将目标图案放入 {data_dir}/target.npy（或 .png/.tiff）"
        ))
    else:
        arr = _try_load_array(target_file)
        if arr is None:
            report.add(CheckResult(
                name="目标图案文件",
                passed=False,
                category=CATEGORY_DATA,
                message=f"文件存在但无法加载: {target_file.name}",
                fix_hint="检查文件是否损坏"
            ))
        elif arr.ndim != 2:
            report.add(CheckResult(
                name="目标图案文件",
                passed=False,
                category=CATEGORY_DATA,
                message=f"目标维度={arr.ndim}，要求 2D，shape={arr.shape}",
                fix_hint="提供 2D 目标图案数组 (H, W)"
            ))
        else:
            report.add(CheckResult(
                name="目标图案文件",
                passed=True,
                category=CATEGORY_DATA,
                message=f"{target_file.name} shape={arr.shape} dtype={arr.dtype}"
            ))

    mask_arr = _try_load_array(mask_file) if mask_file else None
    target_arr = _try_load_array(target_file) if target_file else None
    if mask_arr is not None and target_arr is not None and mask_arr.ndim == 2 and target_arr.ndim == 2:
        if mask_arr.shape != target_arr.shape:
            report.add(CheckResult(
                name="掩模/目标形状一致性",
                passed=False,
                category=CATEGORY_DATA,
                message=f"shape 不匹配: mask{mask_arr.shape} vs target{target_arr.shape}",
                fix_hint="确保 mask 和 target 尺寸相同"
            ))
        else:
            report.add(CheckResult(
                name="掩模/目标形状一致性",
                passed=True,
                category=CATEGORY_DATA,
                message=f"shape 一致: {mask_arr.shape}"
            ))


def check_output_dir(output_dir: Optional[Path], report: DoctorReport):
    if output_dir is None:
        return
    output_dir = Path(output_dir)
    parent = output_dir if output_dir.exists() else output_dir.parent
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        test_file = output_dir / '.write_test'
        test_file.write_text('ok')
        test_file.unlink()
        report.add(CheckResult(
            name="输出目录可写",
            passed=True,
            category=CATEGORY_DATA,
            message=f"可写: {output_dir}"
        ))
    except Exception as e:
        report.add(CheckResult(
            name="输出目录可写",
            passed=False,
            category=CATEGORY_DATA,
            message=f"不可写: {output_dir} ({e})",
            fix_hint=f"检查目录权限: {parent}"
        ))


def check_system_info(report: DoctorReport):
    report.add(CheckResult(
        name="系统信息",
        passed=True,
        category=CATEGORY_ENV,
        message=f"{platform.system()} {platform.release()} | {platform.machine()} | {os.cpu_count()} CPUs"
    ))


def check_matplotlib_backend(report: DoctorReport):
    try:
        import matplotlib
        backend = matplotlib.get_backend()
        is_headless = 'agg' in backend.lower()
        report.add(CheckResult(
            name="Matplotlib 后端",
            passed=True,
            category=CATEGORY_ENV,
            message=f"{backend}" + (" (headless)" if is_headless else "")
        ))
    except Exception as e:
        report.add(CheckResult(
            name="Matplotlib 后端",
            passed=False,
            category=CATEGORY_ENV,
            message=f"无法检测: {e}"
        ))


def check_random_seed(report: DoctorReport):
    seed = 42
    np.random.seed(seed)
    a = np.random.random(10)
    np.random.seed(seed)
    b = np.random.random(10)
    ok = np.allclose(a, b)
    report.add(CheckResult(
        name="随机种子复现",
        passed=ok,
        category=CATEGORY_ENV,
        message="OK" if ok else "不可复现（异常）",
        fix_hint="可能是 NumPy 安装损坏"
    ))


def run_doctor(config_path: Optional[Path] = None,
               output_dir: Optional[Path] = None,
               data_dir: Optional[Path] = None,
               resolved_config: Optional[Dict[str, Any]] = None,
               verbose: bool = True) -> DoctorReport:
    report = DoctorReport()

    check_python_version(report)
    check_venv_active(report)
    check_system_info(report)
    check_all_packages(report)
    check_numba_jit(report)
    check_matplotlib_backend(report)
    check_core_imports(report)
    check_random_seed(report)

    parsed_from_file = check_config_file(config_path, report)
    effective_config = resolved_config if resolved_config is not None else parsed_from_file
    check_resolved_config(effective_config, report)

    check_output_dir(output_dir, report)
    check_data_files(data_dir, report)

    if verbose:
        print(report.summary())

    return report


def preflight_or_exit(config_path: Optional[Path] = None,
                      output_dir: Optional[Path] = None,
                      data_dir: Optional[Path] = None,
                      resolved_config: Optional[Dict[str, Any]] = None,
                      label: str = '') -> DoctorReport:
    """三入口共用前置自检。失败时按分类打印报告并 sys.exit(1)。"""
    print(f"\n>>> 前置自检 [{label or 'preflight'}] ...", file=sys.stderr)
    report = run_doctor(
        config_path=config_path,
        output_dir=output_dir,
        data_dir=data_dir,
        resolved_config=resolved_config,
        verbose=False,
    )

    if report.all_passed:
        print(f">>> 前置自检通过 [{label}]", file=sys.stderr)
        return report

    print(report.summary(), file=sys.stderr)
    cats = report.failures_by_category()
    print(f"\n问题分类: {', '.join(cats.keys())}", file=sys.stderr)
    hints = []
    if CATEGORY_ENV in cats or '依赖包' in cats or '模块导入' in cats:
        hints.append("运行环境/依赖: bash scripts/setup.sh 或 pip install -r requirements.txt")
    if CATEGORY_CONFIG in cats:
        hints.append("配置: 对照 default_config.yaml 检查字段，或 --config 指向正确文件")
    if CATEGORY_DATA in cats:
        hints.append("数据: 检查 --data-dir 目录存在 mask.npy/target.npy，--output 目录可写")
    for h in hints:
        print(f"  - {h}", file=sys.stderr)
    sys.exit(1)


def load_experiment_data(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    从数据目录加载初始掩模和目标图案。

    查找顺序：mask.npy / mask.png / mask.tiff（target 同理）。
    加载失败或 shape 不匹配时抛 PreflightError(category=数据)。

    Returns:
        (initial_mask, target_pattern) 两个 float64 2D 数组
    """
    data_dir = Path(data_dir)
    mask_file = _find_data_file(data_dir, MASK_FILENAMES)
    target_file = _find_data_file(data_dir, TARGET_FILENAMES)

    if mask_file is None:
        raise PreflightError(
            f"数据目录中未找到掩模文件: {data_dir}",
            category=CATEGORY_DATA,
        )
    if target_file is None:
        raise PreflightError(
            f"数据目录中未找到目标文件: {data_dir}",
            category=CATEGORY_DATA,
        )

    mask = _try_load_array(mask_file)
    target = _try_load_array(target_file)

    if mask is None:
        raise PreflightError(f"无法加载掩模文件: {mask_file}", category=CATEGORY_DATA)
    if target is None:
        raise PreflightError(f"无法加载目标文件: {target_file}", category=CATEGORY_DATA)
    if mask.ndim != 2:
        raise PreflightError(f"掩模必须是 2D 数组，当前 ndim={mask.ndim}", category=CATEGORY_DATA)
    if target.ndim != 2:
        raise PreflightError(f"目标必须是 2D 数组，当前 ndim={target.ndim}", category=CATEGORY_DATA)
    if mask.shape != target.shape:
        raise PreflightError(
            f"掩模与目标 shape 不匹配: mask{mask.shape} vs target{target.shape}",
            category=CATEGORY_DATA,
        )

    return mask.astype(np.float64), target.astype(np.float64)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='环境自检工具')
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    parser.add_argument('--output-dir', type=str, default='./results', help='输出目录')
    parser.add_argument('--data-dir', type=str, default=None, help='数据目录')
    args = parser.parse_args()

    report = run_doctor(
        config_path=Path(args.config) if args.config else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        data_dir=Path(args.data_dir) if args.data_dir else None,
    )
    sys.exit(0 if report.all_passed else 1)
