# -*- coding: utf-8 -*-
"""
执行引擎与清单比对测试

覆盖 tools/runner.py（配置驱动批量执行、分目录落盘、汇总）
与 tools/compare.py（跨机器清单比对与差异归因）。
"""

import json
from pathlib import Path

import numpy as np
import pytest

from tools.runner import (
    run_experiment, run_case, _resolve_cases, _deep_merge,
    build_optical_system, build_optimization_config,
    validate_case_config, validate_cases, CaseConfigError,
    compute_timing_stats,
)
from tools.compare import compare_manifests, CompareVerdict


_FAST_CFG = {
    "optical_system": {"wavelength": 193.0, "na": 1.35, "sigma": 0.75},
    "optimization": {"optimizer_type": "gradient_descent", "max_iter": 3,
                     "learning_rate": 0.1, "verbose": False},
    "workload": {"pattern_type": "rectangle", "size": [16, 16],
                 "noise_level": 0.1, "initial": "copy"},
}


class TestConfigDriven:
    def test_deep_merge_overrides_nested(self):
        base = {"a": {"x": 1, "y": 2}, "b": 3}
        merged = _deep_merge(base, {"a": {"y": 9}})
        assert merged == {"a": {"x": 1, "y": 9}, "b": 3}
        assert base["a"]["y"] == 2  # 原配置不被污染

    def test_optical_system_from_config(self):
        opt = build_optical_system({"optical_system": {"na": 0.9}})
        assert opt.na == 0.9
        assert opt.wavelength == 193.0  # 缺省回落

    def test_optimization_config_injects_seed(self):
        cfg = build_optimization_config(_FAST_CFG, seed=7)
        assert cfg.random_seed == 7
        assert cfg.max_iter == 3

    def test_resolve_single_case_when_no_cases(self):
        cases = _resolve_cases(_FAST_CFG)
        assert len(cases) == 1
        assert cases[0][0] == "default"

    def test_resolve_multiple_cases_merges_overrides(self):
        cfg = dict(_FAST_CFG)
        cfg["experiment"] = {"cases": [
            {"name": "a"},
            {"name": "b", "optimization": {"learning_rate": 0.5}},
        ]}
        cases = _resolve_cases(cfg)
        assert [c[0] for c in cases] == ["a", "b"]
        assert cases[1][1]["optimization"]["learning_rate"] == 0.5
        assert cases[0][1]["optimization"]["learning_rate"] == 0.1  # 继承基础


class TestRunnerExecution:
    def test_single_case_produces_artifacts(self, tmp_path):
        result = run_case("smoke", _FAST_CFG, tmp_path,
                          mode="dev", seed=42, repeat=1)
        case_dir = Path(result.output_dir)
        assert case_dir.exists()
        assert (case_dir / "run_manifest.json").exists()
        assert "mse" in result.metrics

    def test_batch_splits_into_subdirs_and_summary(self, tmp_path):
        cfg = dict(_FAST_CFG)
        cfg["experiment"] = {"cases": [{"name": "c1"}, {"name": "c2"}]}
        results = run_experiment(cfg, tmp_path, mode="experiment",
                                 base_seed=42, reporter=lambda _s: None)
        assert len(results) == 2
        assert (tmp_path / "c1" / "run_manifest.json").exists()
        assert (tmp_path / "c2" / "run_manifest.json").exists()
        assert (tmp_path / "summary.csv").exists()
        assert (tmp_path / "batch_manifest.json").exists()

    def test_per_case_seeds_are_offset(self, tmp_path):
        cfg = dict(_FAST_CFG)
        cfg["experiment"] = {"cases": [{"name": "c1"}, {"name": "c2"}]}
        results = run_experiment(cfg, tmp_path, mode="experiment",
                                 base_seed=100, reporter=lambda _s: None)
        assert results[0].seed == 100
        assert results[1].seed == 101

    def test_same_seed_reproducible_metrics(self, tmp_path):
        r1 = run_case("x", _FAST_CFG, tmp_path / "a", mode="experiment", seed=42)
        r2 = run_case("x", _FAST_CFG, tmp_path / "b", mode="experiment", seed=42)
        assert r1.metrics["mse"] == r2.metrics["mse"]
        assert r1.metrics["ssim"] == r2.metrics["ssim"]


class TestCompare:
    def _make(self, tmp_path, name, seed, cfg):
        from tools.reproducibility import write_run_manifest
        d = tmp_path / name
        write_run_manifest(d, mode="experiment", seed=seed, config=cfg)
        return d

    def test_identical_manifests(self, tmp_path):
        a = self._make(tmp_path, "a", 42, _FAST_CFG)
        b = self._make(tmp_path, "b", 42, _FAST_CFG)
        verdict, details = compare_manifests(a, b)
        assert verdict == CompareVerdict.IDENTICAL
        assert details == []

    def test_config_diff_detected(self, tmp_path):
        a = self._make(tmp_path, "a", 42, _FAST_CFG)
        other = dict(_FAST_CFG)
        other["optimization"] = {"max_iter": 999}
        b = self._make(tmp_path, "b", 42, other)
        verdict, details = compare_manifests(a, b)
        assert verdict == CompareVerdict.CONFIG_DIFF
        assert any("CONFIG" in d for d in details)

    def test_seed_diff_is_config(self, tmp_path):
        a = self._make(tmp_path, "a", 42, _FAST_CFG)
        b = self._make(tmp_path, "b", 7, _FAST_CFG)
        verdict, _ = compare_manifests(a, b)
        assert verdict == CompareVerdict.CONFIG_DIFF

    def test_env_diff_detected(self, tmp_path):
        a = self._make(tmp_path, "a", 42, _FAST_CFG)
        b = self._make(tmp_path, "b", 42, _FAST_CFG)
        # 手工篡改 b 的依赖版本，模拟两台机器 numpy 不一致
        mpath = b / "run_manifest.json"
        data = json.loads(mpath.read_text(encoding="utf-8"))
        data["environment"]["packages"]["numpy"] = "0.0.1"
        mpath.write_text(json.dumps(data), encoding="utf-8")
        verdict, details = compare_manifests(a, b)
        assert verdict == CompareVerdict.ENV_DIFF
        assert any("numpy" in d for d in details)

    def test_missing_manifest_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            compare_manifests(tmp_path / "nope", tmp_path / "nope2")


class TestCaseValidation:
    def test_valid_config_no_errors(self):
        assert validate_case_config(_FAST_CFG) == []

    def test_unknown_optimizer_flagged(self):
        cfg = _deep_merge(_FAST_CFG, {"optimization": {"optimizer_type": "sgd_x"}})
        errors = validate_case_config(cfg)
        assert any("optimizer_type" in e for e in errors)

    def test_bad_na_flagged(self):
        cfg = _deep_merge(_FAST_CFG, {"optical_system": {"na": 5.0}})
        assert any("na" in e for e in validate_case_config(cfg))

    def test_nonpositive_max_iter_flagged(self):
        cfg = _deep_merge(_FAST_CFG, {"optimization": {"max_iter": 0}})
        assert any("max_iter" in e for e in validate_case_config(cfg))

    def test_bad_pattern_flagged(self):
        cfg = _deep_merge(_FAST_CFG, {"workload": {"pattern_type": "triangle"}})
        assert any("pattern_type" in e for e in validate_case_config(cfg))

    def test_validate_cases_raises_on_any_failure(self):
        cases = [("ok", _FAST_CFG),
                 ("bad", _deep_merge(_FAST_CFG, {"optimization": {"metric": "xxx"}}))]
        with pytest.raises(CaseConfigError) as exc:
            validate_cases(cases)
        # 失败明细里应包含出错的 case 名
        assert any(name == "bad" for name, _ in exc.value.failures)

    def test_batch_aborts_before_execution_on_bad_case(self, tmp_path):
        cfg = dict(_FAST_CFG)
        cfg["experiment"] = {"cases": [
            {"name": "good"},
            {"name": "broken", "optimization": {"optimizer_type": "nope"}},
        ]}
        with pytest.raises(CaseConfigError):
            run_experiment(cfg, tmp_path, mode="experiment",
                           base_seed=42, reporter=lambda _s: None)
        # 校验在开跑前完成：任何 case 的产物目录都不应被创建
        assert not (tmp_path / "good").exists()
        assert not (tmp_path / "broken").exists()


class TestBenchmarkStats:
    def test_timing_stats_fields(self):
        stats = compute_timing_stats([0.1, 0.2, 0.3])
        assert stats["count"] == 3
        assert stats["mean_sec"] == pytest.approx(0.2)
        assert stats["min_sec"] == pytest.approx(0.1)
        assert stats["max_sec"] == pytest.approx(0.3)
        assert stats["std_sec"] > 0
        assert stats["cv"] == pytest.approx(stats["std_sec"] / stats["mean_sec"])

    def test_single_sample_zero_std(self):
        stats = compute_timing_stats([0.5])
        assert stats["count"] == 1
        assert stats["std_sec"] == 0.0
        assert stats["cv"] == 0.0

    def test_case_result_carries_timing_stats(self, tmp_path):
        r = run_case("t", _FAST_CFG, tmp_path, mode="benchmark", seed=42, repeat=3)
        assert r.timing_stats is not None
        assert r.timing_stats["count"] == 3
        assert len(r.repeat_times) == 3
        row = r.benchmark_row()
        assert row["repeats"] == 3
        assert row["mean_ms"] is not None

    def test_benchmark_report_written(self, tmp_path):
        cfg = dict(_FAST_CFG)
        cfg["experiment"] = {"cases": [{"name": "a"}, {"name": "b"}]}
        run_experiment(cfg, tmp_path, mode="benchmark", base_seed=42,
                       repeat=3, reporter=lambda _s: None)
        bench_csv = tmp_path / "benchmark.csv"
        assert bench_csv.exists()
        content = bench_csv.read_text(encoding="utf-8")
        assert "mean_ms" in content and "cv_pct" in content
        assert "a" in content and "b" in content

    def test_no_benchmark_report_for_experiment(self, tmp_path):
        run_experiment(_FAST_CFG, tmp_path, mode="experiment", base_seed=42,
                       reporter=lambda _s: None)
        assert not (tmp_path / "benchmark.csv").exists()
