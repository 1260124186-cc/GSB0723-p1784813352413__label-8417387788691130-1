#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
统一命令行入口：收敛 dev / experiment / benchmark / doctor / test 五种用法

用法:
    python -m cli dev                          # 开发模式，快速跑通
    python -m cli experiment                   # 批量实验模式，使用 experiment_config.yaml
    python -m cli experiment --config my.yaml  # 指定配置文件
    python -m cli benchmark                    # 性能基准测试
    python -m cli doctor                       # 环境自检
    python -m cli test                         # 运行单元测试

dev / experiment / benchmark 三种模式在真正执行计算之前，都会先运行前置自检，
校验 Python 版本、依赖版本、配置字段合法性、输出目录可写性、数据目录存在性。
失败时按 运行环境/依赖包/模块导入/配置/数据权限 分类报错并退出，不会抛裸异常栈。
"""

import sys
import os
import argparse
import time
import json
import logging
from pathlib import Path
from datetime import datetime

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('NUMBA_CACHE_DIR', '/tmp/numba_cache' if os.path.exists('/tmp') else str(BACKEND_DIR / '.numba_cache'))


from utils.doctor import preflight_or_exit, PreflightError
from utils.runner import run_experiment, load_mode_config, merge_configs, set_global_seed
from utils.config import load_config


def _resolve_output_dir(cfg: dict, cli_output: str = None, default: str = './results') -> Path:
    if cli_output:
        return Path(cli_output)
    return Path(cfg.get('output', {}).get('save_dir', default))


def _load_user_config(config_path_str: str) -> dict:
    """安全加载用户配置文件，失败时给出分类提示并退出（不抛裸异常栈）。"""
    config_path = Path(config_path_str)
    if not config_path.exists():
        print(f"\n[配置] 配置文件不存在: {config_path}", file=sys.stderr)
        print("  -> 检查 --config 路径是否正确", file=sys.stderr)
        sys.exit(1)
    try:
        return load_config(config_path)
    except Exception as e:
        print(f"\n[配置] 配置文件解析失败: {config_path}", file=sys.stderr)
        print(f"  -> {e}", file=sys.stderr)
        print("  -> 检查 YAML 语法（缩进、冒号后空格等）", file=sys.stderr)
        sys.exit(1)


def cmd_dev(args):
    cfg = load_mode_config('dev')
    if args.config:
        cfg = merge_configs(cfg, _load_user_config(args.config))

    output_dir = _resolve_output_dir(cfg, args.output, './results/dev')
    data_dir = Path(args.data_dir) if args.data_dir else None
    config_path = Path(args.config) if args.config else None

    if not args.skip_check:
        preflight_or_exit(
            config_path=config_path,
            output_dir=output_dir,
            data_dir=data_dir,
            resolved_config=cfg,
            label='dev',
        )

    run_experiment(cfg, output_dir=output_dir, data_dir=data_dir,
                   run_self_check=False, label='dev')


def cmd_experiment(args):
    cfg = load_mode_config('experiment')
    if args.config:
        cfg = merge_configs(cfg, _load_user_config(args.config))

    if args.seed is not None:
        cfg.setdefault('optimization', {})['random_seed'] = args.seed

    output_dir = _resolve_output_dir(cfg, args.output, './results/experiment')
    data_dir = Path(args.data_dir) if args.data_dir else None
    config_path = Path(args.config) if args.config else None

    if not args.skip_check:
        preflight_or_exit(
            config_path=config_path,
            output_dir=output_dir,
            data_dir=data_dir,
            resolved_config=cfg,
            label='experiment',
        )

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_label = f"experiment_{timestamp}"
    run_experiment(cfg, output_dir=output_dir, data_dir=data_dir,
                   run_self_check=False, label=run_label)


def cmd_benchmark(args):
    cfg = load_mode_config('benchmark')
    if args.config:
        cfg = merge_configs(cfg, _load_user_config(args.config))

    bench_cfg = cfg.get('benchmark', {})
    warmup = bench_cfg.get('warmup_runs', 2)
    n_runs = bench_cfg.get('n_runs', 5)
    sizes = bench_cfg.get('sizes', [32, 64, 128])
    bench_seed = bench_cfg.get('input_seed', 42)

    output_file = bench_cfg.get('output_file', './results/benchmark/benchmark_results.json')
    output_dir = Path(args.output) if args.output else Path(output_file).parent
    data_dir = Path(args.data_dir) if args.data_dir else None
    config_path = Path(args.config) if args.config else None

    if not args.skip_check:
        preflight_or_exit(
            config_path=config_path,
            output_dir=output_dir,
            data_dir=data_dir,
            resolved_config=cfg,
            label='benchmark',
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use('Agg')

    print("\n" + "=" * 60)
    print("计算光刻仿真框架 - 性能基准测试")
    print(f"输入种子: {bench_seed} (固定，确保跨机器可复现)")
    print("=" * 60)

    from core.imaging import OpticalSystem, PartialCoherentImaging
    from core.fft import fft2d
    from algorithms.mask_optimizer import MaskOptimizer, OptimizationConfig

    optical_system = OpticalSystem(
        wavelength=cfg.get('optical_system', {}).get('wavelength', 193.0),
        na=cfg.get('optical_system', {}).get('na', 1.35),
        sigma=cfg.get('optical_system', {}).get('sigma', 0.75),
    )

    results = {
        'timestamp': datetime.now().isoformat(),
        'python_version': sys.version,
        'platform': sys.platform,
        'numpy_version': np.__version__,
        'input_seed': bench_seed,
        'config': {
            'warmup_runs': warmup,
            'n_runs': n_runs,
            'sizes': sizes,
        },
        'fft': [],
        'imaging': [],
        'optimization': [],
    }

    def _bench(func, args_tuple, n, w):
        for _ in range(w):
            func(*args_tuple)
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            func(*args_tuple)
            times.append(time.perf_counter() - t0)
        return float(np.mean(times)), float(np.std(times))

    print("\n--- FFT 性能 ---")
    print(f"{'尺寸':<12} {'耗时 (ms)':<20}")
    for s in sizes:
        rng = np.random.RandomState(bench_seed + s)
        data = rng.random((s, s))
        mean, std = _bench(fft2d, (data,), n_runs, warmup)
        print(f"{s}x{s:<8} {mean*1000:>8.3f} +/- {std*1000:.3f}")
        results['fft'].append({'size': s, 'mean_ms': mean * 1000, 'std_ms': std * 1000})

    print("\n--- 成像模型性能 ---")
    print(f"{'尺寸':<12} {'初始化 (ms)':<18} {'成像 (ms)':<18}")
    for s in sizes:
        rng = np.random.RandomState(bench_seed + s + 1000)
        mask = rng.random((s, s))

        def _init():
            return PartialCoherentImaging(optical_system, (s, s))

        init_mean, init_std = _bench(_init, (), min(n_runs, 3), min(warmup, 1))
        model = PartialCoherentImaging(optical_system, (s, s))
        img_mean, img_std = _bench(model.compute_aerial_image, (mask,), n_runs, warmup)
        print(f"{s}x{s:<8} {init_mean*1000:>8.3f} +/- {init_std*1000:.3f}   {img_mean*1000:>8.3f} +/- {img_std*1000:.3f}")
        results['imaging'].append({
            'size': s,
            'init_mean_ms': init_mean * 1000,
            'compute_mean_ms': img_mean * 1000,
        })

    print("\n--- 优化迭代性能 ---")
    print(f"{'尺寸':<12} {'单次迭代 (ms)':<20} {'10次迭代 (ms)':<20}")
    for s in sizes:
        if s > 64:
            print(f"{s}x{s:<8} (跳过，尺寸过大)")
            continue
        rng = np.random.RandomState(bench_seed + s + 2000)
        mask = rng.random((s, s))
        target = rng.random((s, s))

        cfg1 = OptimizationConfig(optimizer_type='gradient_descent', max_iter=1,
                                  verbose=False, random_seed=bench_seed)
        opt1 = MaskOptimizer(optical_system, cfg1)
        t1, s1 = _bench(opt1.optimize, (mask, target), min(n_runs, 5), min(warmup, 1))

        cfg10 = OptimizationConfig(optimizer_type='gradient_descent', max_iter=10,
                                   verbose=False, random_seed=bench_seed)
        opt10 = MaskOptimizer(optical_system, cfg10)
        t10, s10 = _bench(opt10.optimize, (mask, target), min(n_runs, 3), min(warmup, 1))

        print(f"{s}x{s:<8} {t1*1000:>8.2f} +/- {s1*1000:.2f}      {t10*1000:>8.2f} +/- {s10*1000:.2f}")
        results['optimization'].append({
            'size': s,
            'iter1_mean_ms': t1 * 1000,
            'iter10_mean_ms': t10 * 1000,
        })

    out_file = output_dir / f'benchmark_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n基准测试结果已保存: {out_file}")
    print("=" * 60)


def cmd_doctor(args):
    config_path = Path(args.config) if args.config else None
    output_dir = Path(args.output_dir) if args.output_dir else Path('./results')
    data_dir = Path(args.data_dir) if args.data_dir else None

    resolved = None
    if config_path is not None and config_path.exists():
        try:
            resolved = load_config(config_path)
        except Exception:
            resolved = None

    preflight_or_exit(
        config_path=config_path,
        output_dir=output_dir,
        data_dir=data_dir,
        resolved_config=resolved,
        label='doctor',
    )


def cmd_test(args):
    import subprocess
    test_dir = str(BACKEND_DIR / 'tests')
    cmd = [sys.executable, '-m', 'pytest', test_dir, '-v', '--tb=short']
    if args.coverage:
        cmd.extend(['--cov=.', '--cov-report=term-missing'])
    os.chdir(str(BACKEND_DIR))
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(
        prog='litho-sim',
        description='计算光刻仿真框架 - 统一命令行入口',
    )
    subparsers = parser.add_subparsers(dest='command', help='运行模式')

    dev_parser = subparsers.add_parser('dev', help='开发模式：小尺寸、少迭代、快速验证')
    dev_parser.add_argument('--config', type=str, default=None, help='覆盖配置文件路径')
    dev_parser.add_argument('--output', type=str, default=None, help='输出目录')
    dev_parser.add_argument('--data-dir', type=str, default=None, help='输入数据目录')
    dev_parser.add_argument('--skip-check', action='store_true', help='跳过前置自检')

    exp_parser = subparsers.add_parser('experiment', help='批量实验模式：固定种子、可复现')
    exp_parser.add_argument('--config', type=str, default=None, help='自定义配置文件路径')
    exp_parser.add_argument('--output', type=str, default=None, help='输出目录')
    exp_parser.add_argument('--data-dir', type=str, default=None, help='输入数据目录')
    exp_parser.add_argument('--seed', type=int, default=None, help='覆盖随机种子')
    exp_parser.add_argument('--skip-check', action='store_true', help='跳过前置自检')

    bench_parser = subparsers.add_parser('benchmark', help='性能基准测试')
    bench_parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    bench_parser.add_argument('--output', type=str, default=None, help='输出目录')
    bench_parser.add_argument('--data-dir', type=str, default=None, help='输入数据目录')
    bench_parser.add_argument('--skip-check', action='store_true', help='跳过前置自检')

    doc_parser = subparsers.add_parser('doctor', help='环境自检：检查依赖、配置、数据目录')
    doc_parser.add_argument('--config', type=str, default=None, help='待验证的配置文件')
    doc_parser.add_argument('--output-dir', type=str, default=None, help='待检查的输出目录')
    doc_parser.add_argument('--data-dir', type=str, default=None, help='待检查的数据目录')

    test_parser = subparsers.add_parser('test', help='运行单元测试')
    test_parser.add_argument('--coverage', action='store_true', help='生成覆盖率报告')

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    commands = {
        'dev': cmd_dev,
        'experiment': cmd_experiment,
        'benchmark': cmd_benchmark,
        'doctor': cmd_doctor,
        'test': cmd_test,
    }

    try:
        commands[args.command](args)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("\n用户中断", file=sys.stderr)
        sys.exit(130)
    except PreflightError as e:
        print(e.format_report(), file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n运行时错误 ({args.command}): {e}", file=sys.stderr)
        logging.exception("未捕获异常")
        print("\n提示：运行 `python -m cli doctor` 可排查环境/配置/数据问题", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
