#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
统一命令行入口 - 计算光刻与版图优化仿真框架

用法:
    litho run [--mode dev|experiment|benchmark] [--config PATH] [--seed N] [--no-check]
    litho benchmark [--config PATH] [--sizes 64,128,256] [--runs N] [--warmup N]
    litho test [--verbose] [--coverage] [--pattern PATTERN]
    litho check [--config PATH] [--data PATH]
    litho info

子命令:
    run         运行掩模优化实验（支持 dev/experiment/benchmark 三种模式）
    benchmark   运行性能基准测试
    test        运行单元测试
    check       运行环境与配置诊断
    info        显示系统与环境信息
"""

import argparse
import sys
import os
import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional, List

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np

from core.imaging import OpticalSystem
from core.metrics import evaluate_all, mse
from algorithms.mask_optimizer import MaskOptimizer, OptimizationConfig
from utils.data_io import create_test_pattern, save_image
from utils.config import load_config, save_config, save_results, validate_config
from utils.logger import setup_logger, OptimizationLogger
from utils.errors import EnvironmentError, ConfigError, DataError
from utils.env_check import (
    run_all_checks, print_diagnostic_summary, CheckCategory
)
from utils.reproducibility import (
    set_global_seed, capture_environment_snapshot,
    save_environment_snapshot, create_experiment_id,
    configure_threading
)

MODE_CONFIG_MAP = {
    'dev': 'config/dev_config.yaml',
    'experiment': 'config/experiment_config.yaml',
    'benchmark': 'config/benchmark_config.yaml',
}

DEFAULT_CONFIG = 'config/default_config.yaml'


def _deep_merge(base: Dict, override: Dict) -> Dict:
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _load_merged_config(mode: str, config_path: Optional[str]) -> Dict[str, Any]:
    """
    加载合并后的配置：default -> mode preset -> user config。
    配置加载失败时抛出 ConfigError，明确归类为配置问题。
    """
    default_path = BACKEND_DIR / DEFAULT_CONFIG
    try:
        base_config = load_config(default_path) if default_path.exists() else {}
    except ConfigError:
        raise
    except Exception as e:
        raise ConfigError(
            f"加载默认配置失败: {e}",
            suggestion="请确认 backend/config/default_config.yaml 文件存在且格式正确。"
        )

    mode_config_file = MODE_CONFIG_MAP.get(mode)
    if mode_config_file:
        mode_path = BACKEND_DIR / mode_config_file
        if mode_path.exists():
            try:
                mode_config = load_config(mode_path)
                base_config = _deep_merge(base_config, mode_config)
            except ConfigError:
                raise

    if config_path:
        try:
            user_config = load_config(Path(config_path))
            base_config = _deep_merge(base_config, user_config)
        except ConfigError:
            raise

    validate_config(base_config, raise_on_error=True)

    return base_config


def _resolve_output_dir(save_dir_str: str) -> Path:
    save_dir = Path(save_dir_str)
    if not save_dir.is_absolute():
        save_dir = BACKEND_DIR / save_dir
    return save_dir


def _build_optical_system(config: Dict) -> OpticalSystem:
    opt = config.get('optical_system', {})
    return OpticalSystem(
        wavelength=opt.get('wavelength', 193.0),
        na=opt.get('na', 1.35),
        sigma=opt.get('sigma', 0.75),
        pixel_size=opt.get('pixel_size', 1.0),
        defocus=opt.get('defocus', 0.0),
        magnification=opt.get('magnification', 4.0),
    )


def _build_opt_config(config: Dict, seed_override: Optional[int] = None) -> OptimizationConfig:
    opt = config.get('optimization', {})
    seed = seed_override if seed_override is not None else opt.get('random_seed')
    bounds_list = opt.get('bounds', [0.0, 1.0])
    return OptimizationConfig(
        optimizer_type=opt.get('optimizer_type', 'gradient_descent'),
        max_iter=opt.get('max_iter', 100),
        learning_rate=opt.get('learning_rate', 0.01),
        tol=opt.get('tol', 1e-6),
        early_stop_patience=opt.get('early_stop_patience', 10),
        lr_scheduler=opt.get('lr_scheduler'),
        lr_decay=opt.get('lr_decay', 0.95),
        lr_step_size=opt.get('lr_step_size', 20),
        metric=opt.get('metric', 'mse'),
        bounds=tuple(bounds_list) if isinstance(bounds_list, list) else (0.0, 1.0),
        verbose=opt.get('verbose', True),
        random_seed=seed,
        population_size=opt.get('population_size', 50),
        crossover_rate=opt.get('crossover_rate', 0.8),
        mutation_rate=opt.get('mutation_rate', 0.1),
    )


def _print_error(err: Exception) -> None:
    category = {
        EnvironmentError: "ENVIRONMENT",
        ConfigError: "CONFIG",
        DataError: "DATA",
    }.get(type(err), "ERROR")
    print(f"\n[ERROR][{category}] {err}", file=sys.stderr)
    if hasattr(err, 'suggestion') and err.suggestion:
        print(f"修复建议:\n{err.suggestion}", file=sys.stderr)


def cmd_run(args):
    mode = args.mode
    config_path = args.config
    seed_override = args.seed
    skip_check = args.no_check
    threads = args.threads

    if threads:
        configure_threading(threads)

    config = _load_merged_config(mode, config_path)

    output_cfg = config.get('output', {})
    save_dir = _resolve_output_dir(output_cfg.get('save_dir', './results'))
    opt_config = _build_opt_config(config, seed_override)
    seed = opt_config.random_seed

    if not skip_check:
        config_file = None
        if config_path:
            config_file = Path(config_path)
        else:
            mode_cfg = MODE_CONFIG_MAP.get(mode)
            if mode_cfg:
                candidate = BACKEND_DIR / mode_cfg
                if candidate.exists():
                    config_file = candidate

        try:
            run_all_checks(
                config_path=config_file,
                output_dir=save_dir,
                seed=seed,
                mode=mode,
                verbose=True
            )
        except (EnvironmentError, ConfigError, DataError) as e:
            _print_error(e)
            if mode == 'experiment':
                sys.exit(1)
            else:
                print("\n(非实验模式，跳过检查继续运行...)", file=sys.stderr)

    set_global_seed(seed)

    log_level_name = output_cfg.get('log_level', 'INFO')
    log_level = getattr(logging, log_level_name.upper(), logging.INFO)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_images = output_cfg.get('save_images', True)

    logger = setup_logger('litho_sim', level=log_level,
                          log_file=str(save_dir / f'run_{mode}.log'))

    exp_id = create_experiment_id(config, seed)
    logger.info(f"实验ID: {exp_id}")
    logger.info(f"运行模式: {mode}")
    logger.info(f"随机种子: {seed}")

    if mode == 'experiment':
        snapshot_path = save_environment_snapshot(save_dir, config, seed, experiment_id=exp_id)
        logger.info(f"环境快照已保存: {snapshot_path}")

    image_size = tuple(config.get('image_size', [64, 64]))
    if isinstance(image_size, int):
        image_size = (image_size, image_size)

    logger.info(f"图像尺寸: {image_size}")

    target_pattern = create_test_pattern(
        'rectangle', size=image_size,
        x_start=image_size[0] // 4, x_end=3 * image_size[0] // 4,
        y_start=image_size[1] // 4, y_end=3 * image_size[1] // 4
    )

    rng = np.random.RandomState(seed if seed is not None else None)
    initial_mask = target_pattern + 0.1 * rng.randn(*image_size)
    initial_mask = np.clip(initial_mask, 0, 1)

    optical_system = _build_optical_system(config)
    optimizer = MaskOptimizer(optical_system=optical_system, config=opt_config)

    opt_logger = OptimizationLogger('optimization', log_dir=str(save_dir))
    opt_logger.start(config={
        'mode': mode, 'optimizer': opt_config.optimizer_type,
        'max_iter': opt_config.max_iter, 'seed': seed,
        'image_size': image_size, 'experiment_id': exp_id,
    })

    logger.info("开始优化...")
    start_time = time.time()
    result = optimizer.optimize(initial_mask=initial_mask, target_image=target_pattern)
    elapsed = time.time() - start_time

    opt_logger.end(
        final_loss=result.final_metrics.mse,
        final_metrics=result.final_metrics.to_dict(),
        success=result.converged,
        message=result.message
    )

    logger.info(f"优化完成 - 耗时: {elapsed:.2f}s, 迭代: {result.total_iterations}")
    logger.info(f"初始 MSE: {result.initial_metrics.mse:.6e} -> 最终 MSE: {result.final_metrics.mse:.6e}")
    logger.info(f"初始 SSIM: {result.initial_metrics.ssim:.4f} -> 最终 SSIM: {result.final_metrics.ssim:.4f}")

    save_config(config, save_dir / f'config_{exp_id}.yaml')

    results_dict = {
        'experiment_id': exp_id,
        'mode': mode,
        'initial_mse': result.initial_metrics.mse,
        'final_mse': result.final_metrics.mse,
        'initial_ssim': result.initial_metrics.ssim,
        'final_ssim': result.final_metrics.ssim,
        'initial_mae': result.initial_metrics.mae,
        'final_mae': result.final_metrics.mae,
        'total_iterations': result.total_iterations,
        'total_time': result.total_time,
        'converged': result.converged,
        'message': result.message,
        'loss_history': result.loss_history,
        'optimized_mask': result.optimized_mask,
        'final_wafer_image': result.final_wafer_image,
    }
    save_results(results_dict, save_dir, prefix=f'opt_{exp_id}', save_arrays=True)

    if save_images:
        try:
            from utils.visualization import plot_optimization_summary, plot_error_curve
            plot_optimization_summary(result, save_path=str(save_dir / f'summary_{exp_id}.png'), show=False)
            plot_error_curve(result.loss_history, log_scale=True,
                           save_path=str(save_dir / f'convergence_{exp_id}.png'), show=False)
            logger.info("图像已保存")
        except Exception as e:
            logger.warning(f"图像保存失败: {e}")

    logger.info(f"结果保存在: {save_dir.absolute()}")
    return result


def cmd_benchmark(args):
    config_path = args.config
    sizes_str = args.sizes
    n_runs = args.runs
    warmup = args.warmup
    skip_check = args.no_check

    config = _load_merged_config('benchmark', config_path)

    bench_cfg = config.get('benchmark', {})
    if not n_runs:
        n_runs = bench_cfg.get('timed_runs', 5)
    if not warmup:
        warmup = bench_cfg.get('warmup_runs', 2)

    if sizes_str:
        sizes = []
        for s in sizes_str.split(','):
            s = s.strip()
            dim = int(s)
            sizes.append((dim, dim))
    else:
        raw_sizes = bench_cfg.get('test_sizes', [[64, 64], [128, 128], [256, 256]])
        sizes = [tuple(s) for s in raw_sizes]

    output_cfg = config.get('output', {})
    save_dir = _resolve_output_dir(output_cfg.get('save_dir', './results/benchmark'))

    if not skip_check:
        config_file = None
        if config_path:
            config_file = Path(config_path)
        else:
            candidate = BACKEND_DIR / MODE_CONFIG_MAP['benchmark']
            if candidate.exists():
                config_file = candidate

        try:
            run_all_checks(
                config_path=config_file,
                output_dir=save_dir,
                seed=42,
                mode='benchmark',
                verbose=True
            )
        except EnvironmentError as e:
            _print_error(e)
            sys.exit(1)
        except (ConfigError, DataError) as e:
            _print_error(e)
            sys.exit(1)

    log_level = getattr(logging, output_cfg.get('log_level', 'WARNING').upper(), logging.WARNING)
    save_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger('benchmark', level=log_level)

    set_global_seed(42)

    print("\n" + "=" * 70)
    print("  计算光刻仿真框架 - 性能基准测试")
    print("=" * 70)
    print(f"  预热次数: {warmup}  |  计时次数: {n_runs}")
    print(f"  测试尺寸: {sizes}")
    snapshot = capture_environment_snapshot()
    print(f"  Python: {snapshot['python_version']}  |  NumPy: {snapshot['packages'].get('numpy')}  |  Numba: {snapshot['packages'].get('numba')}")
    print("=" * 70)

    from core.imaging import PartialCoherentImaging
    from core.fft import fft2d
    from core.metrics import mse as mse_func

    results = {}

    print("\n[1/4] FFT 性能测试")
    print("-" * 70)
    print(f"  {'尺寸':<14} {'平均 (ms)':<14} {'标准差 (ms)':<14}")
    fft_results = []
    for size in sizes:
        data = np.random.random(size)
        for _ in range(warmup):
            fft2d(data)
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            fft2d(data)
            times.append(time.perf_counter() - t0)
        mean_ms = np.mean(times) * 1000
        std_ms = np.std(times) * 1000
        fft_results.append({'size': size, 'mean_ms': mean_ms, 'std_ms': std_ms})
        print(f"  {str(size):<14} {mean_ms:>8.3f}       {std_ms:>8.3f}")
    results['fft'] = fft_results

    print("\n[2/4] 成像模型性能测试")
    print("-" * 70)
    print(f"  {'尺寸':<14} {'平均 (ms)':<14} {'标准差 (ms)':<14}")
    optics = _build_optical_system(config)
    imaging_results = []
    for size in sizes:
        mask = np.random.random(size)
        model = PartialCoherentImaging(optics, size)
        for _ in range(warmup):
            model.compute_aerial_image(mask)
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model.compute_aerial_image(mask)
            times.append(time.perf_counter() - t0)
        mean_ms = np.mean(times) * 1000
        std_ms = np.std(times) * 1000
        imaging_results.append({'size': size, 'mean_ms': mean_ms, 'std_ms': std_ms})
        print(f"  {str(size):<14} {mean_ms:>8.3f}       {std_ms:>8.3f}")
    results['imaging'] = imaging_results

    print("\n[3/4] 误差指标性能测试")
    print("-" * 70)
    print(f"  {'尺寸':<14} {'MSE (ms)':<14} {'SSIM (ms)':<14}")
    metrics_results = []
    for size in sizes:
        img1 = np.random.random(size)
        img2 = np.random.random(size)
        for _ in range(warmup):
            mse_func(img1, img2)
        mse_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            mse_func(img1, img2)
            mse_times.append(time.perf_counter() - t0)
        from core.metrics import ssim as ssim_func
        ssim_times = []
        for _ in range(max(1, n_runs // 2)):
            t0 = time.perf_counter()
            ssim_func(img1, img2)
            ssim_times.append(time.perf_counter() - t0)
        metrics_results.append({
            'size': size,
            'mse_mean_ms': np.mean(mse_times) * 1000,
            'ssim_mean_ms': np.mean(ssim_times) * 1000,
        })
        print(f"  {str(size):<14} {np.mean(mse_times)*1000:>8.4f}       {np.mean(ssim_times)*1000:>8.3f}")
    results['metrics'] = metrics_results

    print("\n[4/4] 优化迭代性能测试")
    print("-" * 70)
    print(f"  {'尺寸':<14} {'单次迭代 (ms)':<18} {'10次迭代 (ms)':<18}")
    opt_results = []
    test_sizes_opt = [(min(s[0], 64), min(s[1], 64)) for s in sizes]
    for size in test_sizes_opt:
        mask = np.random.random(size)
        target = np.random.random(size)
        cfg1 = OptimizationConfig(optimizer_type='gradient_descent', max_iter=1, verbose=False)
        opt1 = MaskOptimizer(optical_system=optics, config=cfg1)
        for _ in range(max(1, warmup // 2)):
            opt1.optimize(mask.copy(), target)
        times_1 = []
        for _ in range(max(1, n_runs // 2)):
            t0 = time.perf_counter()
            opt1.optimize(mask.copy(), target)
            times_1.append(time.perf_counter() - t0)

        cfg10 = OptimizationConfig(optimizer_type='gradient_descent', max_iter=10, verbose=False)
        opt10 = MaskOptimizer(optical_system=optics, config=cfg10)
        for _ in range(max(1, warmup // 2)):
            opt10.optimize(mask.copy(), target)
        times_10 = []
        for _ in range(max(1, n_runs // 2)):
            t0 = time.perf_counter()
            opt10.optimize(mask.copy(), target)
            times_10.append(time.perf_counter() - t0)

        t1_mean = np.mean(times_1) * 1000
        t10_mean = np.mean(times_10) * 1000
        opt_results.append({'size': size, 'iter1_ms': t1_mean, 'iter10_ms': t10_mean})
        print(f"  {str(size):<14} {t1_mean:>8.2f}           {t10_mean:>8.2f}")
    results['optimization'] = opt_results

    save_results(results, save_dir, prefix='benchmark', save_arrays=False)
    save_environment_snapshot(save_dir, config, seed=42)

    print("\n" + "=" * 70)
    print("  基准测试完成!")
    print(f"  结果保存在: {save_dir.absolute()}")
    print("=" * 70 + "\n")


def cmd_test(args):
    import subprocess
    verbose = args.verbose
    coverage = args.coverage
    pattern = args.pattern

    cmd = [sys.executable, '-m', 'pytest', str(BACKEND_DIR / 'tests')]
    if verbose:
        cmd.append('-v')
    if coverage:
        cmd.extend(['--cov=.', '--cov-report=term-missing'])
    if pattern:
        cmd.append('-k')
        cmd.append(pattern)

    print(f"运行: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(BACKEND_DIR))
    sys.exit(result.returncode)


def cmd_check(args):
    config_path = Path(args.config) if args.config else None
    data_paths = [Path(p) for p in args.data] if args.data else None
    mode = args.mode if hasattr(args, 'mode') else 'experiment'

    print_diagnostic_summary()

    actual_seed = None
    if config_path is not None:
        try:
            user_config = load_config(config_path)
            opt_section = user_config.get('optimization', {})
            actual_seed = opt_section.get('random_seed')
        except ConfigError:
            pass

    output_dir = None
    if config_path is not None:
        try:
            merged = _load_merged_config(mode, str(config_path))
            save_dir_str = merged.get('output', {}).get('save_dir', './results')
            output_dir = _resolve_output_dir(save_dir_str)
        except (ConfigError, Exception):
            pass

    try:
        result = run_all_checks(
            config_path=config_path,
            output_dir=output_dir,
            data_paths=data_paths,
            seed=actual_seed,
            mode=mode,
            verbose=True
        )
        if result['failed'] == 0:
            print("\n所有检查通过，可以运行实验。")
        else:
            sys.exit(1)
    except (EnvironmentError, ConfigError, DataError) as e:
        _print_error(e)
        sys.exit(1)


def cmd_info(args):
    print_diagnostic_summary()
    snapshot = capture_environment_snapshot()
    print("已安装包版本:")
    for pkg, ver in snapshot['packages'].items():
        status = ver if ver else "未安装"
        print(f"  {pkg:<20} {status}")
    print()

    config_files = list((BACKEND_DIR / 'config').glob('*_config.yaml'))
    print("可用配置文件:")
    for cf in sorted(config_files):
        print(f"  {cf.name}")
    print()

    print("运行模式:")
    print(f"  {'dev':<14} 开发模式 - 32x32、20次迭代、快速验证")
    print(f"  {'experiment':<14} 实验模式 - 64x64、100次迭代、固定种子、保存环境快照")
    print(f"  {'benchmark':<14} 基准模式 - 多尺寸性能测试")
    print()

    print("常用命令 (CLI):")
    print("  python cli.py run --mode dev")
    print("  python cli.py run --mode experiment --seed 123")
    print("  python cli.py benchmark")
    print("  python cli.py test --verbose")
    print("  python cli.py check")
    print()

    print("常用命令 (Makefile):")
    print("  make dev / make experiment / make benchmark")
    print("  make test / make check / make info")
    print()

    print("常用命令 (Docker):")
    print("  docker compose up --build experiment")
    print("  docker compose --profile dev up dev")
    print("  docker compose --profile benchmark up benchmark")
    print()


def main():
    parser = argparse.ArgumentParser(
        prog='litho',
        description='计算光刻与版图优化仿真框架 - 统一命令行入口',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
运行模式说明:
  dev         开发模式：小尺寸(32x32)、少迭代(20次)、DEBUG日志、不保存图像，快速验证
  experiment  实验模式：标准尺寸(64x64)、全迭代(100次)、固定种子(42)、保存环境快照和全部结果
  benchmark   基准模式：多种尺寸性能测试、预热后计时、输出性能报告

示例:
  litho run --mode dev                          # 快速开发验证
  litho run --mode experiment --seed 123        # 指定种子的正式实验
  litho run --mode experiment --config my.yaml  # 使用自定义配置
  litho benchmark --sizes 64,128,256 --runs 10  # 自定义基准测试
  litho test --verbose                          # 详细测试输出
  litho check --config my.yaml                  # 诊断指定配置
        """
    )
    subparsers = parser.add_subparsers(dest='command', help='子命令')

    run_parser = subparsers.add_parser('run', help='运行掩模优化实验')
    run_parser.add_argument('--mode', choices=['dev', 'experiment', 'benchmark'],
                           default='experiment', help='运行模式 (默认: experiment)')
    run_parser.add_argument('--config', type=str, default=None, help='自定义配置文件路径')
    run_parser.add_argument('--seed', type=int, default=None, help='覆盖随机种子')
    run_parser.add_argument('--threads', type=int, default=None, help='限制计算线程数')
    run_parser.add_argument('--no-check', action='store_true', help='跳过环境检查')

    bench_parser = subparsers.add_parser('benchmark', help='运行性能基准测试')
    bench_parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    bench_parser.add_argument('--sizes', type=str, default=None, help='测试尺寸（逗号分隔，如 64,128,256）')
    bench_parser.add_argument('--runs', type=int, default=None, help='计时运行次数')
    bench_parser.add_argument('--warmup', type=int, default=None, help='预热次数')
    bench_parser.add_argument('--no-check', action='store_true', help='跳过环境检查')

    test_parser = subparsers.add_parser('test', help='运行单元测试')
    test_parser.add_argument('--verbose', '-v', action='store_true', help='详细输出')
    test_parser.add_argument('--coverage', action='store_true', help='生成覆盖率报告')
    test_parser.add_argument('--pattern', '-k', type=str, default=None, help='筛选测试用例')

    check_parser = subparsers.add_parser('check', help='环境与配置诊断')
    check_parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    check_parser.add_argument('--data', action='append', default=None, help='数据文件路径（可多次指定）')
    check_parser.add_argument('--mode', choices=['dev', 'experiment', 'benchmark'],
                             default='experiment', help='运行模式（影响种子检查逻辑）')

    subparsers.add_parser('info', help='显示系统信息')

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    commands = {
        'run': cmd_run,
        'benchmark': cmd_benchmark,
        'test': cmd_test,
        'check': cmd_check,
        'info': cmd_info,
    }

    try:
        commands[args.command](args)
    except KeyboardInterrupt:
        print("\n\n用户中断。", file=sys.stderr)
        sys.exit(130)
    except (EnvironmentError, ConfigError, DataError) as e:
        _print_error(e)
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR][UNEXPECTED] {e.__class__.__name__}: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
