# -*- coding: utf-8 -*-
"""
工程化工具测试：复现性与体检 (doctor)

只测试 tools/ 下的交付层逻辑，不触及算法实现。
"""

import json
from pathlib import Path

import pytest

from tools.reproducibility import (
    seed_everything, collect_env_manifest, write_run_manifest,
    enforce_single_thread,
)
from tools.doctor import (
    Category, check_config, check_output_dir, check_data_path,
    check_smoke, check_python, run_diagnostics,
)


class TestReproducibility:
    def test_seed_everything_makes_numpy_deterministic(self):
        import numpy as np
        seed_everything(123)
        a = np.random.randn(10)
        seed_everything(123)
        b = np.random.randn(10)
        assert np.array_equal(a, b)

    def test_seed_none_returns_none(self):
        assert seed_everything(None) is None

    def test_seed_returns_used_seed(self):
        assert seed_everything(7) == 7

    def test_enforce_single_thread_sets_env(self):
        import os
        enforce_single_thread()
        assert os.environ["OMP_NUM_THREADS"] == "1"

    def test_env_manifest_has_key_fields(self):
        m = collect_env_manifest()
        assert "python_version" in m
        assert "platform" in m
        assert "packages" in m
        assert "numpy" in m["packages"]

    def test_write_run_manifest(self, tmp_path):
        path = write_run_manifest(
            tmp_path, mode="experiment", seed=42,
            config={"optimization": {"max_iter": 10}},
        )
        assert path.exists()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        assert data["mode"] == "experiment"
        assert data["seed"] == 42
        assert data["config_hash"] is not None


class TestDoctor:
    def test_python_check_passes(self):
        assert check_python().ok

    def test_missing_config_is_config_category(self, tmp_path):
        r = check_config(tmp_path / "nope.yaml")
        assert not r.ok
        assert r.category == Category.CONFIG

    def test_valid_config_passes(self):
        r = check_config(Path("config/default_config.yaml"))
        assert r.ok

    def test_invalid_config_is_config_category(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("optical_system:\n  na: 9.9\noptimization:\n  max_iter: 10\n",
                       encoding="utf-8")
        r = check_config(bad)
        assert not r.ok
        assert r.category == Category.CONFIG

    def test_missing_data_is_data_category(self, tmp_path):
        r = check_data_path(tmp_path / "missing_data")
        assert not r.ok
        assert r.category == Category.DATA

    def test_output_dir_writable(self, tmp_path):
        assert check_output_dir(tmp_path / "out").ok

    def test_smoke_passes(self):
        assert check_smoke().ok

    def test_category_exit_codes_distinct(self):
        codes = {c.exit_code for c in Category}
        assert len(codes) == len(Category)

    def test_run_diagnostics_all_pass(self, tmp_path):
        ok, category = run_diagnostics(
            output_dir=tmp_path, reporter=lambda _s: None,
        )
        assert ok
        assert category is None

    def test_run_diagnostics_reports_config_failure(self, tmp_path):
        ok, category = run_diagnostics(
            config_path=tmp_path / "missing.yaml",
            output_dir=tmp_path,
            reporter=lambda _s: None,
        )
        assert not ok
        assert category == Category.CONFIG
