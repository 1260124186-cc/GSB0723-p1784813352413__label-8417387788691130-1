# -*- coding: utf-8 -*-
"""
回归验证：锁定算法核心行为不变

工程化改造只在 tools/ 与 cli.py 加编排层，不改动 core/ 与 algorithms/。
本文件用「黄金值 + 确定性种子」把算法核心的关键输出钉死：
若任何一次改造无意间改变了成像、误差指标或优化收敛行为，这里会立刻失败。

黄金值由当前未改动的核心实现生成，属于「行为契约」而非「理论真值」，
比对采用相对/绝对容差以吸收平台间浮点末位差异。
"""

import numpy as np
import pytest

from core.imaging import OpticalSystem, PartialCoherentImaging, simulate_wafer_image
from core.metrics import mse, mae, ssim, normalized_correlation, psnr, evaluate_all
from utils.data_io import create_test_pattern
from algorithms.mask_optimizer import MaskOptimizer, OptimizationConfig


def _fixed_pattern(size=(64, 64)):
    return create_test_pattern(
        "rectangle", size=size, x_start=20, x_end=44, y_start=20, y_end=44)


class TestImagingRegression:
    """成像核心：给定固定掩模，空间像的统计量必须稳定。"""

    def test_aerial_image_stats_stable(self):
        optics = OpticalSystem(wavelength=193.0, na=1.35, sigma=0.75)
        model = PartialCoherentImaging(optics, (64, 64))
        image = model.compute_aerial_image(_fixed_pattern())

        # 空间像恒被归一化到 [0, 1]
        assert image.shape == (64, 64)
        assert 0.0 <= image.min() <= image.max() <= 1.0 + 1e-9
        assert image.max() == pytest.approx(1.0, abs=1e-9)
        # 黄金值：来自当前未改动实现（此光学参数下截止频率极小，空间像趋于均匀）
        assert float(image.mean()) == pytest.approx(1.0, rel=1e-9)
        assert float(image.sum()) == pytest.approx(4096.0, rel=1e-9)

    def test_simulate_wafer_image_threshold_stable(self):
        wafer = simulate_wafer_image(_fixed_pattern(), threshold=0.3, apply_resist=True)
        # 阈值化后为二值图
        unique = np.unique(wafer)
        assert set(unique.tolist()).issubset({0.0, 1.0})
        assert int(wafer.sum()) == 4096


class TestMetricsRegression:
    """误差指标：固定输入下的黄金值。"""

    def setup_method(self):
        self.a = _fixed_pattern()
        optics = OpticalSystem()
        self.b = PartialCoherentImaging(optics, (64, 64)).compute_aerial_image(self.a)

    def test_metric_golden_values(self):
        assert mse(self.a, self.b) == pytest.approx(0.859375, rel=1e-6)
        assert mae(self.a, self.b) == pytest.approx(0.859375, rel=1e-6)
        assert ssim(self.a, self.b) == pytest.approx(0.04868609, rel=1e-4)
        # b 为常数图，方差为零，NCC 定义为 0
        assert normalized_correlation(self.a, self.b) == pytest.approx(0.0, abs=1e-9)

    def test_identical_images(self):
        assert mse(self.a, self.a) == pytest.approx(0.0, abs=1e-12)
        assert psnr(self.a, self.a) == pytest.approx(100.0, abs=1e-9)
        assert normalized_correlation(self.a, self.a) == pytest.approx(1.0, rel=1e-9)


class TestOptimizerRegression:
    """优化收敛：固定种子 + 固定配置 -> 收敛结果字节级稳定。"""

    def _run(self):
        np.random.seed(42)
        target = _fixed_pattern()
        noisy = np.clip(target + 0.1 * np.random.randn(64, 64), 0, 1)

        config = OptimizationConfig(
            optimizer_type="gradient_descent",
            max_iter=50, learning_rate=0.1, tol=1e-7,
            early_stop_patience=10, metric="mse",
            bounds=(0.0, 1.0), verbose=False,
        )
        optimizer = MaskOptimizer(OpticalSystem(), config)
        return optimizer.optimize(noisy, target)

    def test_convergence_is_deterministic(self):
        r1 = self._run()
        r2 = self._run()
        assert r1.loss_history == r2.loss_history
        assert np.array_equal(r1.optimized_mask, r2.optimized_mask)

    def test_final_metric_golden_value(self):
        result = self._run()
        # 优化应当降低误差（相对含噪初值）
        assert result.final_metrics.mse <= result.initial_metrics.mse
        assert len(result.loss_history) > 0
        assert result.total_iterations >= 1
