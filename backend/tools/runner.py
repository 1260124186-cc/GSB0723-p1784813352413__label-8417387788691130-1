# -*- coding: utf-8 -*-
"""
共享执行引擎 (shared execution engine)

dev / experiment / benchmark 三种运行方式共用本模块，区别只在于「跑几个 case、
是否重复计时、产物落在哪个子目录」，而不再是各跑各的脚本。这样做的目的：

  1. 单一执行链路：三种模式走同一条 配置 -> 成像 -> 优化 -> 评估 -> 落盘 流水线，
     消除「experiment 只是 runpy 一个示例」的假批量；
  2. 配置真正驱动执行：optical_system / optimization / workload 全部来自配置，
     experiment 支持 `experiment.cases` 批量跑并按 case 分目录落盘；
  3. 产物可对比：每个 case 落盘 run_manifest.json（配置指纹 + 种子 + 依赖 + 代码版本），
     批次再汇总 summary.csv 与 batch_manifest.json。

本模块只调用 core/ 与 algorithms/ 的**现有公开 API**，不修改其行为。
"""

import copy
import time
import logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from core.imaging import OpticalSystem
from algorithms.mask_optimizer import MaskOptimizer, OptimizationConfig
from utils.data_io import create_test_pattern
from utils.config import save_results
from tools.reproducibility import seed_everything, write_run_manifest

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 默认工作负载：与原 examples/run_optimization 的规模保持一致，
# 保证「日常开发」跑出来的东西和以前手动跑的一致，只是改为配置驱动。
# ---------------------------------------------------------------------------
_DEFAULT_WORKLOAD: Dict[str, Any] = {
    "pattern_type": "rectangle",
    "size": [64, 64],
    "pattern_kwargs": {"x_start": 20, "x_end": 44, "y_start": 20, "y_end": 44},
    "noise_level": 0.1,   # 叠加到初始掩模上的高斯噪声强度
    "initial": "copy",    # 'copy' = 以目标为初值再加噪；'zeros' = 全零初值
}


@dataclass
class CaseResult:
    """单个 case 的执行结果摘要（用于汇总与跨机比对）。"""
    name: str
    seed: Optional[int]
    optimizer_type: str
    output_dir: str
    metrics: Dict[str, float]
    total_iterations: int
    total_time: float
    converged: bool
    repeat_times: List[float] = field(default_factory=list)
    timing_stats: Optional[Dict[str, float]] = None  # repeat 计时统计（benchmark）

    def summary_row(self) -> Dict[str, Any]:
        return {
            "case": self.name,
            "seed": self.seed,
            "optimizer": self.optimizer_type,
            "mse": self.metrics.get("mse"),
            "mae": self.metrics.get("mae"),
            "ssim": self.metrics.get("ssim"),
            "iterations": self.total_iterations,
            "time_sec": round(self.total_time, 4),
            "converged": self.converged,
        }

    def benchmark_row(self) -> Dict[str, Any]:
        """benchmark 横向对比行：以 repeat 计时统计为主。"""
        s = self.timing_stats or {}
        return {
            "case": self.name,
            "optimizer": self.optimizer_type,
            "repeats": s.get("count", len(self.repeat_times) or 1),
            "mean_ms": _round(s.get("mean_sec"), 3, scale=1000),
            "std_ms": _round(s.get("std_sec"), 3, scale=1000),
            "min_ms": _round(s.get("min_sec"), 3, scale=1000),
            "max_ms": _round(s.get("max_sec"), 3, scale=1000),
            "cv_pct": _round(s.get("cv"), 2, scale=100),  # 变异系数(%)，衡量波动
            "final_mse": self.metrics.get("mse"),
        }


def _round(value: Optional[float], ndigits: int, *, scale: float = 1.0):
    """安全四舍五入（None 透传），可选先乘 scale（如秒→毫秒、比例→百分比）。"""
    if value is None:
        return None
    return round(value * scale, ndigits)


def compute_timing_stats(times: List[float]) -> Dict[str, float]:
    """
    由多次重复的耗时计算可横向比较的统计量。

    返回均值/标准差/极值/变异系数(cv=std/mean)，cv 用于直观判断结果稳定性。
    """
    arr = np.asarray(times, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        "count": int(arr.size),
        "mean_sec": mean,
        "std_sec": std,
        "min_sec": float(arr.min()),
        "max_sec": float(arr.max()),
        "cv": (std / mean) if mean > 0 else 0.0,
    }


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并配置，override 优先。用于把 case 覆盖项叠加到基础配置上。"""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


# 与 core/algorithms 实际支持的取值对齐；配置里出现未知值应在开跑前就判定为 CONFIG 失败，
# 而不是等到 optimize() 内部抛异常才发现（那时已浪费前序 case 的算力）。
_KNOWN_OPTIMIZERS = {"gradient_descent", "bfgs", "newton", "genetic", "pso"}
_KNOWN_METRICS = {"mse", "mae", "ssim"}
_KNOWN_PATTERNS = {"rectangle", "circle", "line", "checkerboard", "random"}


class CaseConfigError(Exception):
    """
    case 级配置校验失败，统一归类为 CONFIG 失败。

    携带每个失败 case 的明细，便于 CLI 一次性报出所有问题并按 CONFIG 退出码退出。
    """

    def __init__(self, failures: List[Tuple[str, List[str]]]):
        self.failures = failures  # [(case_name, [错误明细, ...]), ...]
        lines = []
        for name, errors in failures:
            for err in errors:
                lines.append(f"  [case={name}] {err}")
        super().__init__("case 配置校验未通过:\n" + "\n".join(lines))


def validate_case_config(cfg: Dict[str, Any]) -> List[str]:
    """
    校验单个 case（已按最终合并结果）的配置，返回错误明细列表（空表示通过）。

    校验点覆盖执行链路真正会用到的字段：光学系统取值范围、优化器/指标/图案是否受支持、
    迭代与学习率是否为正、工作负载尺寸是否合法等。
    """
    errors: List[str] = []

    # ---- 光学系统 ----
    optics = cfg.get("optical_system", {}) or {}
    if optics.get("wavelength", 193.0) <= 0:
        errors.append("optical_system.wavelength 必须为正数")
    na = optics.get("na", 1.35)
    if not 0 < na <= 2:
        errors.append(f"optical_system.na 必须在 (0, 2] 内，当前 {na}")
    sigma = optics.get("sigma", 0.75)
    if not 0 <= sigma <= 1:
        errors.append(f"optical_system.sigma 必须在 [0, 1] 内，当前 {sigma}")
    if optics.get("pixel_size", 1.0) <= 0:
        errors.append("optical_system.pixel_size 必须为正数")

    # ---- 优化参数 ----
    opt = cfg.get("optimization", {}) or {}
    optimizer_type = str(opt.get("optimizer_type", "gradient_descent")).lower()
    if optimizer_type not in _KNOWN_OPTIMIZERS:
        errors.append(
            f"optimization.optimizer_type='{optimizer_type}' 不受支持，"
            f"可选: {sorted(_KNOWN_OPTIMIZERS)}")
    metric = str(opt.get("metric", "mse")).lower()
    if metric not in _KNOWN_METRICS:
        errors.append(
            f"optimization.metric='{metric}' 不受支持，可选: {sorted(_KNOWN_METRICS)}")
    if opt.get("max_iter", 100) <= 0:
        errors.append("optimization.max_iter 必须为正整数")
    if opt.get("learning_rate", 0.01) <= 0:
        errors.append("optimization.learning_rate 必须为正数")
    bounds = opt.get("bounds", [0.0, 1.0])
    if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2
            and bounds[0] < bounds[1]):
        errors.append(f"optimization.bounds 必须是 [下界, 上界] 且下界<上界，当前 {bounds}")

    # ---- 工作负载 ----
    wl = _deep_merge(_DEFAULT_WORKLOAD, cfg.get("workload", {}) or {})
    pattern = str(wl.get("pattern_type", "rectangle")).lower()
    if pattern not in _KNOWN_PATTERNS:
        errors.append(
            f"workload.pattern_type='{pattern}' 不受支持，可选: {sorted(_KNOWN_PATTERNS)}")
    size = wl.get("size", [64, 64])
    if not (isinstance(size, (list, tuple)) and len(size) == 2
            and all(isinstance(v, int) and v > 0 for v in size)):
        errors.append(f"workload.size 必须是两个正整数 [H, W]，当前 {size}")
    if float(wl.get("noise_level", 0.0)) < 0:
        errors.append("workload.noise_level 不能为负")
    if wl.get("initial", "copy") not in ("copy", "zeros"):
        errors.append(f"workload.initial 只能是 'copy' 或 'zeros'，当前 {wl.get('initial')}")

    return errors


def validate_cases(cases: List[Tuple[str, Dict[str, Any]]]) -> None:
    """
    在批次开跑前逐个校验所有 case 的最终合并配置。

    只要有任意 case 不通过，就汇总所有失败并抛出 CaseConfigError（归类为 CONFIG）。
    """
    failures: List[Tuple[str, List[str]]] = []
    for name, cfg in cases:
        errors = validate_case_config(cfg)
        if errors:
            failures.append((name, errors))
    if failures:
        raise CaseConfigError(failures)


def build_optical_system(cfg: Dict[str, Any]) -> OpticalSystem:
    """根据配置构建光学系统，缺省字段回落到 OpticalSystem 默认值。"""
    opt = cfg.get("optical_system", {}) or {}
    return OpticalSystem(
        wavelength=opt.get("wavelength", 193.0),
        na=opt.get("na", 1.35),
        sigma=opt.get("sigma", 0.75),
        pixel_size=opt.get("pixel_size", 1.0),
        defocus=opt.get("defocus", 0.0),
        magnification=opt.get("magnification", 4.0),
    )


def build_optimization_config(cfg: Dict[str, Any],
                              seed: Optional[int]) -> OptimizationConfig:
    """把配置里的 optimization 段翻译成 OptimizationConfig。"""
    opt = cfg.get("optimization", {}) or {}
    bounds = opt.get("bounds", [0.0, 1.0])
    if isinstance(bounds, list):
        bounds = tuple(bounds)
    return OptimizationConfig(
        optimizer_type=opt.get("optimizer_type", "gradient_descent"),
        max_iter=opt.get("max_iter", 100),
        learning_rate=opt.get("learning_rate", 0.01),
        tol=float(opt.get("tol", 1e-6)),
        early_stop_patience=opt.get("early_stop_patience", 10),
        lr_scheduler=opt.get("lr_scheduler", None),
        lr_decay=opt.get("lr_decay", 0.95),
        lr_step_size=opt.get("lr_step_size", 20),
        metric=opt.get("metric", "mse"),
        bounds=bounds,
        verbose=opt.get("verbose", False),
        random_seed=seed,  # 由执行引擎统一注入，保证 case 级可复现
        population_size=opt.get("population_size", 50),
        crossover_rate=opt.get("crossover_rate", 0.8),
        mutation_rate=opt.get("mutation_rate", 0.1),
    )


def _build_workload(cfg: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    构建目标图案与（含噪）初始掩模。

    在调用前应已 seed_everything，故此处的 randn 是可复现的。
    """
    wl = _deep_merge(_DEFAULT_WORKLOAD, cfg.get("workload", {}) or {})
    size = tuple(wl["size"])

    target = create_test_pattern(
        wl["pattern_type"], size=size, **(wl.get("pattern_kwargs") or {})
    )

    if wl["initial"] == "zeros":
        initial = np.zeros(size, dtype=np.float64)
    else:
        initial = target.copy()

    noise_level = float(wl.get("noise_level", 0.0))
    if noise_level > 0:
        initial = np.clip(initial + noise_level * np.random.randn(*size), 0.0, 1.0)

    return target, initial


def run_case(case_name: str,
             cfg: Dict[str, Any],
             output_root: Union[str, Path],
             *,
             mode: str,
             seed: Optional[int],
             repeat: int = 1) -> CaseResult:
    """
    执行单个 case：配置 -> 成像/优化 -> 评估 -> 分目录落盘 -> 写清单。

    Args:
        case_name: case 名称，用作产物子目录名。
        cfg: 已合并好的该 case 完整配置。
        output_root: 批次产物根目录。
        mode: 运行方式（dev/experiment/benchmark），写入清单。
        seed: 该 case 使用的随机种子。
        repeat: 优化重复次数（benchmark 计时用，>1 时记录每次耗时）。

    Returns:
        CaseResult 摘要。
    """
    case_dir = Path(output_root) / case_name
    case_dir.mkdir(parents=True, exist_ok=True)

    optical_system = build_optical_system(cfg)
    opt_config = build_optimization_config(cfg, seed)

    repeat_times: List[float] = []
    result = None
    for r in range(max(1, repeat)):
        # 每次重复都重置随机源，保证「初值+算法随机性」在同一 seed 下完全一致
        seed_everything(seed)
        target, initial = _build_workload(cfg)

        optimizer = MaskOptimizer(optical_system=optical_system, config=opt_config)
        t0 = time.perf_counter()
        result = optimizer.optimize(initial_mask=initial, target_image=target)
        repeat_times.append(time.perf_counter() - t0)

    metrics = result.final_metrics.to_dict()

    # repeat 计时统计：benchmark 用它做横向比较（均值/波动等）
    timing_stats = compute_timing_stats(repeat_times)

    # 落盘：结果数组 + 标量 + 历史
    results_dict: Dict[str, Any] = {
        "initial_mse": result.initial_metrics.mse,
        "final_mse": result.final_metrics.mse,
        "initial_ssim": result.initial_metrics.ssim,
        "final_ssim": result.final_metrics.ssim,
        "total_iterations": result.total_iterations,
        "total_time": result.total_time,
        "converged": result.converged,
        "loss_history": result.loss_history,
        "optimized_mask": result.optimized_mask,
        "final_wafer_image": result.final_wafer_image,
    }
    save_results(results_dict, case_dir, prefix=case_name)

    # 每个 case 落盘可对比清单：配置指纹 + 种子 + 依赖 + 代码版本
    write_run_manifest(case_dir, mode=mode, seed=seed, config=cfg)

    logger.info(
        f"[case={case_name}] optimizer={opt_config.optimizer_type} "
        f"seed={seed} final_mse={metrics['mse']:.6e} "
        f"iters={result.total_iterations} "
        f"mean_time={timing_stats['mean_sec']*1000:.2f}ms "
        f"(±{timing_stats['std_sec']*1000:.2f}ms, n={timing_stats['count']})"
    )

    return CaseResult(
        name=case_name,
        seed=seed,
        optimizer_type=opt_config.optimizer_type,
        output_dir=str(case_dir),
        metrics=metrics,
        total_iterations=result.total_iterations,
        total_time=result.total_time,
        converged=result.converged,
        repeat_times=repeat_times,
        timing_stats=timing_stats,
    )


def _resolve_cases(config: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """
    解析出待执行的 case 列表。

    - 若配置含 `experiment.cases`（列表），逐个把 case 覆盖项合并到基础配置；
    - 否则退化为单个名为 'default' 的 case（dev 场景）。
    """
    experiment = config.get("experiment", {}) or {}
    cases = experiment.get("cases")

    base = {k: v for k, v in config.items() if k != "experiment"}

    if not cases:
        return [("default", base)]

    resolved: List[Tuple[str, Dict[str, Any]]] = []
    for idx, case in enumerate(cases):
        name = case.get("name", f"case_{idx:02d}")
        overrides = {k: v for k, v in case.items() if k != "name"}
        resolved.append((name, _deep_merge(base, overrides)))
    return resolved


def run_experiment(config: Dict[str, Any],
                   output_root: Union[str, Path],
                   *,
                   mode: str,
                   base_seed: Optional[int],
                   repeat: int = 1,
                   reporter=logger.info) -> List[CaseResult]:
    """
    执行一个批次（一个或多个 case），统一落盘并汇总。

    Args:
        config: 完整配置（可含 experiment.cases）。
        output_root: 批次产物根目录（各 case 落入其下子目录）。
        mode: 运行方式。
        base_seed: 批次基准种子；每个 case 用 base_seed + 索引，互不干扰又可复现。
        repeat: 每个 case 的重复次数（benchmark 计时）。

    Returns:
        各 case 的结果摘要列表。
    """
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    cases = _resolve_cases(config)

    # 开跑前逐个校验每个 case 的最终合并配置；不通过则整批不执行，
    # 由调用方（CLI）捕获 CaseConfigError 并按 CONFIG 退出码退出。
    validate_cases(cases)

    reporter(f"批次开始：mode={mode}，共 {len(cases)} 个 case，产物根目录 {output_root}")

    results: List[CaseResult] = []
    for idx, (name, case_cfg) in enumerate(cases):
        # 每个 case 独立种子：base_seed 为 None 时保持不固定
        case_seed = None if base_seed is None else base_seed + idx
        results.append(run_case(
            name, case_cfg, output_root,
            mode=mode, seed=case_seed, repeat=repeat,
        ))

    _write_batch_summary(results, output_root, mode=mode, base_seed=base_seed)
    reporter(f"批次完成：{len(results)} 个 case，汇总见 {output_root / 'summary.csv'}")

    # benchmark 额外产出可直接横向比较的统计摘要表
    if mode == "benchmark":
        _write_benchmark_report(results, output_root, reporter=reporter)

    return results


def _write_benchmark_report(results: List[CaseResult],
                            output_root: Path,
                            *,
                            reporter=logger.info) -> None:
    """
    产出 benchmark 横向对比表：benchmark.csv（机器可读）+ 控制台对齐表格（人读）。

    统计量来自各 case 的 repeat 计时：均值/标准差/极值/变异系数(cv)。
    """
    import csv

    rows = [r.benchmark_row() for r in results]
    if not rows:
        return

    # 机器可读 CSV
    csv_path = output_root / "benchmark.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 人读对齐表格
    headers = ["case", "optimizer", "repeats", "mean_ms", "std_ms",
               "min_ms", "max_ms", "cv_pct", "final_mse"]
    widths = {h: max(len(h), *(len(str(row[h])) for row in rows)) for h in headers}
    sep = "  "

    def fmt(row):
        return sep.join(str(row[h]).ljust(widths[h]) for h in headers)

    lines = ["", "=" * 60, "benchmark 横向对比（耗时统计，单位 ms；cv_pct 为波动系数）",
             "=" * 60,
             sep.join(h.ljust(widths[h]) for h in headers)]
    lines += [fmt(row) for row in rows]
    lines.append("=" * 60)
    lines.append(f"对比表已写入: {csv_path}")
    reporter("\n".join(lines))


def _write_batch_summary(results: List[CaseResult],
                         output_root: Path,
                         *,
                         mode: str,
                         base_seed: Optional[int]) -> None:
    """写批次汇总 summary.csv 与 batch_manifest.json，便于横向对比。"""
    import csv
    import json

    summary_path = output_root / "summary.csv"
    rows = [r.summary_row() for r in results]
    if rows:
        with open(summary_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    batch_manifest = {
        "mode": mode,
        "base_seed": base_seed,
        "num_cases": len(results),
        "cases": [asdict(r) for r in results],
    }
    with open(output_root / "batch_manifest.json", "w", encoding="utf-8") as f:
        json.dump(batch_manifest, f, indent=2, ensure_ascii=False, default=str)
