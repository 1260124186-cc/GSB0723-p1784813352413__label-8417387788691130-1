# -*- coding: utf-8 -*-
"""
实验运行器：基于配置文件执行掩模优化实验

该模块提供统一的实验执行入口，从 YAML 配置读取参数，
确保随机种子固定、结果可复现，并自动保存元数据。

被 CLI 的 dev / experiment 子命令调用，也可被批量脚本 import 使用。
"""

import sys
import os
import json
import time
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
from copy import deepcopy

import numpy as np
import yaml

from core.imaging import OpticalSystem, PartialCoherentImaging
from core.fft import fft2d, compute_power_spectrum
from core.metrics import evaluate_all
from algorithms.mask_optimizer import MaskOptimizer, OptimizationConfig
from utils.data_io import create_test_pattern
from utils.visualization import (
    plot_mask, plot_frequency_domain,
    plot_error_curve, plot_comparison, plot_optimization_summary
)
from utils.logger import setup_logger
from utils.config import save_results, save_config
from utils.doctor import run_doctor, PreflightError, load_experiment_data, CATEGORY_DATA


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / 'config' / 'default_config.yaml'
MODE_CONFIG_DIR = Path(__file__).resolve().parent.parent / 'config'


def set_global_seed(seed: Optional[int]):
    if seed is not None:
        np.random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)


def load_mode_config(mode: str) -> Dict[str, Any]:
    if mode == 'dev':
        path = MODE_CONFIG_DIR / 'dev_config.yaml'
    elif mode == 'experiment':
        path = MODE_CONFIG_DIR / 'experiment_config.yaml'
    elif mode == 'benchmark':
        path = MODE_CONFIG_DIR / 'benchmark_config.yaml'
    else:
        path = DEFAULT_CONFIG_PATH

    if not path.exists():
        raise FileNotFoundError(f"模式配置文件不存在: {path}")

    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def merge_configs(base: Dict, override: Dict) -> Dict:
    result = deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = merge_configs(result[k], v)
        else:
            result[k] = v
    return result


def build_optical_system(cfg: Dict) -> OpticalSystem:
    o = cfg.get('optical_system', {})
    return OpticalSystem(
        wavelength=o.get('wavelength', 193.0),
        na=o.get('na', 1.35),
        sigma=o.get('sigma', 0.75),
        pixel_size=o.get('pixel_size', 1.0),
        defocus=o.get('defocus', 0.0),
        magnification=o.get('magnification', 4.0),
    )


def build_optimization_config(cfg: Dict) -> OptimizationConfig:
    o = cfg.get('optimization', {})
    bounds = o.get('bounds', [0.0, 1.0])
    if isinstance(bounds, list):
        bounds = tuple(bounds)
    return OptimizationConfig(
        optimizer_type=o.get('optimizer_type', 'gradient_descent'),
        max_iter=o.get('max_iter', 100),
        learning_rate=o.get('learning_rate', 0.01),
        tol=o.get('tol', 1e-6),
        early_stop_patience=o.get('early_stop_patience', 10),
        lr_scheduler=o.get('lr_scheduler', None),
        lr_decay=o.get('lr_decay', 0.95),
        lr_step_size=o.get('lr_step_size', 20),
        metric=o.get('metric', 'mse'),
        bounds=bounds,
        verbose=o.get('verbose', True),
        random_seed=o.get('random_seed', None),
        population_size=o.get('population_size', 50),
        crossover_rate=o.get('crossover_rate', 0.8),
        mutation_rate=o.get('mutation_rate', 0.1),
    )


def run_experiment(config: Dict[str, Any],
                   output_dir: Optional[Path] = None,
                   data_dir: Optional[Path] = None,
                   run_self_check: bool = True,
                   label: str = 'experiment') -> Dict[str, Any]:
    out_cfg = config.get('output', {})
    if output_dir is None:
        output_dir = Path(out_cfg.get('save_dir', './results'))
    output_dir = Path(output_dir)

    if run_self_check:
        report = run_doctor(
            output_dir=output_dir,
            data_dir=data_dir,
            resolved_config=config,
            verbose=False,
        )
        if not report.all_passed:
            cats = report.failures_by_category()
            primary = next(iter(cats.keys()), 'unknown')
            raise PreflightError(
                message=f"前置检查未通过，共 {len(report.failures)} 项失败",
                category=primary,
                failures=report.failures,
            )

    seed = config.get('optimization', {}).get('random_seed')
    set_global_seed(seed)

    output_dir.mkdir(parents=True, exist_ok=True)

    log_level_name = out_cfg.get('log_level', 'INFO')
    log_level = getattr(logging, log_level_name.upper(), logging.INFO)
    log_file = str(output_dir / f'{label}.log')

    logger = setup_logger(f'litho_sim.{label}', level=log_level, log_file=log_file)
    logger.info("=" * 60)
    logger.info(f"实验开始 [{label}] | seed={seed}")
    logger.info(f"输出目录: {output_dir.absolute()}")
    logger.info("=" * 60)

    img_cfg = config.get('image', {})
    data_source = 'synthetic'

    if data_dir is not None:
        logger.info(f"从数据目录加载输入: {data_dir}")
        try:
            initial_mask, target_pattern = load_experiment_data(data_dir)
        except PreflightError:
            raise
        except Exception as e:
            raise PreflightError(
                f"加载数据失败: {e}",
                category=CATEGORY_DATA,
            )
        image_size = initial_mask.shape
        pattern_type = 'from_data_dir'
        data_source = f'data_dir:{data_dir}'
        logger.info(f"数据加载成功: mask shape={initial_mask.shape}, target shape={target_pattern.shape}")
    else:
        img_size_val = img_cfg.get('size', 64)
        if isinstance(img_size_val, int):
            image_size = (img_size_val, img_size_val)
        else:
            image_size = tuple(img_size_val)
        pattern_type = img_cfg.get('pattern_type', 'rectangle')

        logger.info(f"图像尺寸: {image_size}")
        logger.info(f"图案类型: {pattern_type}")

        target_pattern = create_test_pattern(
            pattern_type,
            size=image_size,
            x_start=image_size[0] // 4,
            x_end=3 * image_size[0] // 4,
            y_start=image_size[1] // 4,
            y_end=3 * image_size[1] // 4,
        )
        initial_mask = target_pattern.copy()

    optical_system = build_optical_system(config)
    logger.info(f"光学系统: wavelength={optical_system.wavelength}, na={optical_system.na}, sigma={optical_system.sigma}")

    opt_config = build_optimization_config(config)
    logger.info(f"优化器: {opt_config.optimizer_type}, max_iter={opt_config.max_iter}, lr={opt_config.learning_rate}")

    set_global_seed(seed)
    if data_dir is not None:
        noisy_mask = initial_mask.copy()
        logger.info("使用数据目录中的掩模作为初始点（不添加噪声）")
    else:
        noise_scale = 0.1
        noisy_mask = initial_mask + noise_scale * np.random.randn(*image_size)
        noisy_mask = np.clip(noisy_mask, 0, 1)
        logger.info(f"已添加噪声 (scale={noise_scale}) 到初始掩模")

    mask_optimizer = MaskOptimizer(optical_system=optical_system, config=opt_config)

    t0 = time.time()
    result = mask_optimizer.optimize(
        initial_mask=noisy_mask,
        target_image=target_pattern,
    )
    elapsed = time.time() - t0

    logger.info(f"优化完成: 初始 MSE={result.initial_metrics.mse:.6e}, 最终 MSE={result.final_metrics.mse:.6e}")
    logger.info(f"迭代次数: {result.total_iterations}, 耗时: {elapsed:.2f}s, 收敛: {result.converged}")

    save_images = out_cfg.get('save_images', True)
    save_history = out_cfg.get('save_history', True)
    image_format = out_cfg.get('image_format', 'png')

    if save_images:
        plot_optimization_summary(result, save_path=str(output_dir / f'optimization_summary.{image_format}'), show=False)
        plot_error_curve(result.loss_history, title='优化收敛曲线', log_scale=True,
                         save_path=str(output_dir / f'convergence_curve.{image_format}'), show=False)
        mask_spectrum = fft2d(initial_mask, shift=True)
        plot_frequency_domain(mask_spectrum, title='掩模频谱',
                              save_path=str(output_dir / f'frequency_domain.{image_format}'), show=False)
        plot_comparison(
            images=[result.initial_mask, result.optimized_mask, result.target_image,
                    result.initial_wafer_image, result.final_wafer_image],
            titles=['初始掩模', '优化后掩模', '目标图像', '初始成像', '最终成像'],
            main_title='掩模优化前后对比',
            save_path=str(output_dir / f'comparison.{image_format}'), show=False,
        )

    save_config(config, output_dir / 'resolved_config.yaml')

    results_dict = {
        'label': label,
        'seed': seed,
        'data_source': data_source,
        'image_size': list(image_size),
        'pattern_type': pattern_type,
        'optimizer_type': opt_config.optimizer_type,
        'max_iter': opt_config.max_iter,
        'learning_rate': opt_config.learning_rate,
        'initial_mse': result.initial_metrics.mse,
        'final_mse': result.final_metrics.mse,
        'initial_ssim': result.initial_metrics.ssim,
        'final_ssim': result.final_metrics.ssim,
        'initial_ncc': result.initial_metrics.ncc,
        'final_ncc': result.final_metrics.ncc,
        'initial_psnr': result.initial_metrics.psnr,
        'final_psnr': result.final_metrics.psnr,
        'total_iterations': result.total_iterations,
        'total_time': elapsed,
        'converged': result.converged,
        'message': result.message,
        'loss_history': result.loss_history if save_history else [],
        'optimized_mask': result.optimized_mask,
        'final_wafer_image': result.final_wafer_image,
        'timestamp': datetime.now().isoformat(),
    }

    saved_files = save_results(results_dict, output_dir, prefix=label)
    logger.info("保存的文件:")
    for key, path in saved_files.items():
        logger.info(f"  {key}: {path}")

    metadata = {
        'label': label,
        'seed': seed,
        'python_version': sys.version,
        'platform': sys.platform,
        'numpy_version': np.__version__,
        'timestamp': datetime.now().isoformat(),
        'final_mse': result.final_metrics.mse,
        'total_iterations': result.total_iterations,
        'total_time': elapsed,
        'converged': result.converged,
    }
    with open(output_dir / f'{label}_metadata.json', 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info("=" * 60)
    logger.info(f"实验完成 [{label}]")
    logger.info("=" * 60)

    return results_dict


def run_batch_experiments(config_overrides: list,
                          base_config: Dict[str, Any],
                          output_root: Path,
                          label_prefix: str = 'batch') -> list:
    results = []
    for i, override in enumerate(config_overrides):
        cfg = merge_configs(base_config, override)
        label = f"{label_prefix}_{i:03d}"
        out_dir = output_root / label
        try:
            r = run_experiment(cfg, output_dir=out_dir, run_self_check=(i == 0), label=label)
            results.append({'label': label, 'status': 'ok', 'final_mse': r['final_mse']})
        except Exception as e:
            results.append({'label': label, 'status': 'failed', 'error': str(e)})
    return results
