# -*- coding: utf-8 -*-
"""
配置模块：参数配置文件解析、结果保存、配置验证

该模块提供YAML/JSON配置文件解析、深度验证和结果保存功能。
配置加载和验证失败时抛出 ConfigError，包含明确的修复建议。
"""

import numpy as np
from typing import Dict, Any, Optional, Union, List
from pathlib import Path
import json
import logging
from datetime import datetime

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    加载配置文件

    支持YAML和JSON格式。文件不存在、格式不支持或解析失败时抛出 ConfigError。

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典

    Raises:
        ConfigError: 文件不存在、格式错误或解析失败
    """
    from utils.errors import ConfigError

    config_path = Path(config_path)

    if not config_path.exists():
        raise ConfigError(
            f"配置文件不存在: {config_path}",
            suggestion=(
                f"请检查路径是否正确。可用的内置配置:\n"
                f"  config/dev_config.yaml       (开发模式)\n"
                f"  config/experiment_config.yaml (实验模式)\n"
                f"  config/benchmark_config.yaml  (基准测试)\n"
                f"  config/default_config.yaml    (默认参数)\n"
                f"或使用 --config 指定自定义配置文件路径。"
            ),
            details={'path': str(config_path)}
        )

    suffix = config_path.suffix.lower()

    if suffix not in ('.yaml', '.yml', '.json'):
        raise ConfigError(
            f"不支持的配置文件格式: {suffix} (文件: {config_path})",
            suggestion="请使用 .yaml/.yml 或 .json 格式的配置文件。",
            details={'path': str(config_path), 'suffix': suffix}
        )

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            if suffix in ('.yaml', '.yml'):
                config = yaml.safe_load(f)
            else:
                config = json.load(f)
    except yaml.YAMLError as e:
        raise ConfigError(
            f"YAML 解析失败: {config_path}\n  {e}",
            suggestion="请检查 YAML 缩进和语法格式（缩进用空格、冒号后加空格）。",
            details={'path': str(config_path), 'error': str(e)}
        )
    except json.JSONDecodeError as e:
        raise ConfigError(
            f"JSON 解析失败: {config_path}\n  {e}",
            suggestion="请检查 JSON 语法格式（引号、逗号、括号匹配）。",
            details={'path': str(config_path), 'error': str(e)}
        )

    if config is None:
        raise ConfigError(
            f"配置文件为空: {config_path}",
            suggestion="配置文件需要包含至少 optical_system 和 optimization 两个段。",
            details={'path': str(config_path)}
        )

    if not isinstance(config, dict):
        raise ConfigError(
            f"配置文件顶层必须是键值对（字典），实际类型: {type(config).__name__}",
            suggestion="检查文件内容是否正确，顶层应为 key: value 格式。",
            details={'path': str(config_path)}
        )

    logger.info(f"加载配置文件: {config_path}")
    return config


def save_config(config: Dict[str, Any],
                config_path: Union[str, Path],
                format: str = 'yaml') -> None:
    """
    保存配置文件

    Args:
        config: 配置字典
        config_path: 保存路径
        format: 文件格式 ('yaml' 或 'json')
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)

    config = _convert_numpy_types(config)

    with open(config_path, 'w', encoding='utf-8') as f:
        if format == 'yaml':
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        elif format == 'json':
            json.dump(config, f, indent=2, ensure_ascii=False)
        else:
            from utils.errors import ConfigError
            raise ConfigError(
                f"不支持的保存格式: {format}",
                suggestion="请使用 'yaml' 或 'json' 格式。"
            )

    logger.info(f"保存配置文件: {config_path}")


def _convert_numpy_types(obj: Any) -> Any:
    """递归转换numpy类型为Python原生类型"""
    if isinstance(obj, dict):
        return {k: _convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_numpy_types(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj


def save_results(results: Dict[str, Any],
                 output_dir: Union[str, Path],
                 prefix: str = 'result',
                 save_arrays: bool = True) -> Dict[str, str]:
    """
    保存优化结果

    Args:
        results: 结果字典，可包含numpy数组
        output_dir: 输出目录
        prefix: 文件名前缀
        save_arrays: 是否单独保存numpy数组为.npy文件

    Returns:
        保存的文件路径字典
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    saved_files = {}

    scalar_data = {}
    array_data = {}

    for key, value in results.items():
        if isinstance(value, np.ndarray):
            array_data[key] = value
        else:
            scalar_data[key] = value

    if scalar_data:
        json_path = output_dir / f'{prefix}_{timestamp}.json'
        scalar_data = _convert_numpy_types(scalar_data)

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(scalar_data, f, indent=2, ensure_ascii=False)

        saved_files['json'] = str(json_path)
        logger.info(f"保存标量结果: {json_path}")

    if save_arrays and array_data:
        for key, arr in array_data.items():
            npy_path = output_dir / f'{prefix}_{key}_{timestamp}.npy'
            np.save(npy_path, arr)
            saved_files[f'npy_{key}'] = str(npy_path)
            logger.info(f"保存数组 {key}: {npy_path}")

    if 'loss_history' in results:
        csv_path = output_dir / f'{prefix}_history_{timestamp}.csv'
        history = results['loss_history']

        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write('iteration,loss\n')
            for i, loss in enumerate(history):
                f.write(f'{i},{loss}\n')

        saved_files['csv'] = str(csv_path)
        logger.info(f"保存历史数据: {csv_path}")

    return saved_files


def load_results(result_path: Union[str, Path]) -> Dict[str, Any]:
    """
    加载保存的结果

    Args:
        result_path: 结果文件路径（JSON或NPY）

    Returns:
        结果字典
    """
    from utils.errors import DataError

    result_path = Path(result_path)

    if not result_path.exists():
        raise DataError(
            f"结果文件不存在: {result_path}",
            suggestion="请检查文件路径是否正确。"
        )

    suffix = result_path.suffix.lower()

    if suffix == '.json':
        with open(result_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    elif suffix == '.npy':
        return {'data': np.load(result_path)}
    else:
        raise DataError(
            f"不支持的结果文件格式: {suffix}",
            suggestion="支持的格式: .json, .npy"
        )


def create_default_config() -> Dict[str, Any]:
    """
    创建默认配置

    Returns:
        默认配置字典
    """
    return {
        'optical_system': {
            'wavelength': 193.0,
            'na': 1.35,
            'sigma': 0.75,
            'pixel_size': 1.0,
            'defocus': 0.0,
            'magnification': 4.0
        },
        'optimization': {
            'optimizer_type': 'gradient_descent',
            'max_iter': 100,
            'learning_rate': 0.01,
            'tol': 1e-6,
            'early_stop_patience': 10,
            'lr_scheduler': None,
            'metric': 'mse',
            'bounds': [0.0, 1.0],
            'random_seed': 42,
            'population_size': 50,
            'crossover_rate': 0.8,
            'mutation_rate': 0.1
        },
        'output': {
            'save_dir': './results',
            'save_images': True,
            'save_history': True
        }
    }


def validate_config(config: Dict[str, Any], raise_on_error: bool = False) -> bool:
    """
    深度验证配置有效性

    检查必需字段、数据类型和取值范围。当 raise_on_error=True 时，
    验证失败抛出 ConfigError（含修复建议），否则返回 False 并记录错误日志。

    Args:
        config: 配置字典
        raise_on_error: 是否在验证失败时抛出 ConfigError

    Returns:
        是否有效

    Raises:
        ConfigError: 当 raise_on_error=True 且配置无效时
    """
    from utils.errors import ConfigError

    errors = []

    if 'optical_system' not in config:
        errors.append("缺少必要字段: optical_system（光学系统参数）")
    if 'optimization' not in config:
        errors.append("缺少必要字段: optimization（优化参数）")

    if errors:
        msg = "配置验证失败:\n" + "\n".join(f"  - {e}" for e in errors)
        suggestion = "请参考 config/default_config.yaml 补充缺失的字段。"
        if raise_on_error:
            raise ConfigError(msg, suggestion=suggestion)
        logger.error(msg)
        return False

    optics = config.get('optical_system', {})

    wavelength = optics.get('wavelength')
    if wavelength is None or wavelength <= 0:
        errors.append(f"optical_system.wavelength 必须为正数，当前值: {wavelength}")

    na = optics.get('na')
    if na is None or not (0 < na <= 2):
        errors.append(f"optical_system.na 必须在 (0, 2] 范围内，当前值: {na}")

    sigma = optics.get('sigma')
    if sigma is None or not (0 <= sigma <= 1):
        errors.append(f"optical_system.sigma 必须在 [0, 1] 范围内，当前值: {sigma}")

    pixel_size = optics.get('pixel_size')
    if pixel_size is not None and pixel_size <= 0:
        errors.append(f"optical_system.pixel_size 必须为正数，当前值: {pixel_size}")

    opt = config.get('optimization', {})

    valid_optimizers = {'gradient_descent', 'bfgs', 'newton', 'genetic', 'pso', 'rl'}
    opt_type = opt.get('optimizer_type', '')
    if opt_type and opt_type.lower() not in valid_optimizers:
        errors.append(
            f"optimization.optimizer_type '{opt_type}' 无效，"
            f"可选值: {', '.join(sorted(valid_optimizers))}"
        )

    max_iter = opt.get('max_iter')
    if max_iter is None or max_iter <= 0:
        errors.append(f"optimization.max_iter 必须为正整数，当前值: {max_iter}")

    lr = opt.get('learning_rate')
    if lr is not None and lr <= 0:
        errors.append(f"optimization.learning_rate 必须为正数，当前值: {lr}")

    tol = opt.get('tol')
    if tol is not None and tol < 0:
        errors.append(f"optimization.tol 必须为非负数，当前值: {tol}")

    bounds = opt.get('bounds')
    if bounds is not None:
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            errors.append(f"optimization.bounds 必须是 [min, max] 格式的长度为2的列表，当前值: {bounds}")
        elif bounds[0] >= bounds[1]:
            errors.append(f"optimization.bounds 最小值必须小于最大值，当前值: {bounds}")

    valid_metrics = {'mse', 'mae', 'ssim'}
    metric = opt.get('metric', '')
    if metric and metric.lower() not in valid_metrics:
        errors.append(
            f"optimization.metric '{metric}' 无效，可选值: {', '.join(sorted(valid_metrics))}"
        )

    pop_size = opt.get('population_size')
    if pop_size is not None and pop_size <= 0:
        errors.append(f"optimization.population_size 必须为正整数，当前值: {pop_size}")

    if errors:
        msg = "配置参数验证失败:\n" + "\n".join(f"  - {e}" for e in errors)
        suggestion = "请修正上述参数值后重试。参考 config/default_config.yaml 中的合法取值。"
        if raise_on_error:
            raise ConfigError(msg, suggestion=suggestion)
        for e in errors:
            logger.error(e)
        return False

    logger.info("配置验证通过")
    return True
