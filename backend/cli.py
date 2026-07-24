#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
统一命令入口 (unified CLI)

把此前散落在 README 里的多条命令收敛到一个入口，并明确区分三种运行方式，
三种方式共用 tools/runner.py 这一条执行链路（配置 -> 成像 -> 优化 -> 评估 -> 落盘）：

    python -m cli dev          日常开发：单 case 快跑，体检软告警，产物 results/dev/
    python -m cli experiment   批量实验：按配置 experiment.cases 批量跑，分目录落盘，
                               强制体检 + 固定种子 + 每 case 落 run_manifest.json + 批次 summary
    python -m cli benchmark     性能基准：同一链路 + --repeat 多次计时
    python -m cli test          单元测试：等价 pytest tests/
    python -m cli doctor        仅体检：环境/配置/数据/运行时 分层排障
    python -m cli compare A B   比对两份运行清单，自动判断差异属 配置/环境/代码

三种「跑实验」的方式差别只在 case 数量、是否重复计时、产物子目录，
执行逻辑完全同源，避免 experiment 沦为「只跑一个示例」。

本入口只做「编排 + 复现 + 体检 + 比对」，通过 core/ 与 algorithms/ 的公开 API 组织执行，
不修改任何算法实现，保证实验行为零差异（另有回归测试守护）。
"""

import os
import sys
import argparse
from pathlib import Path

# 让 `python -m cli` 与 `python cli.py` 都能定位到 backend 包。
_BACKEND_DIR = Path(__file__).resolve().parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

# 在 import numpy 之前固定线程数，最大化数值一致性。
from tools.reproducibility import (  # noqa: E402
    enforce_single_thread, collect_env_manifest,
)
enforce_single_thread()

from tools.doctor import run_diagnostics, Category  # noqa: E402
from utils.logger import setup_logger  # noqa: E402

DEFAULT_SEED = 42


def _load_config(config_path):
    """加载配置文件；未指定则返回空 dict（执行引擎回落到内置默认）。"""
    if not config_path:
        return {}
    from utils.config import load_config
    return load_config(config_path)


def _preflight(args, *, strict: bool, logger) -> None:
    """运行前体检。strict=True 时不过即按失败类别退出。"""
    ok, category = run_diagnostics(
        config_path=Path(args.config) if args.config else None,
        output_dir=Path(args.output),
        data_path=Path(args.data) if getattr(args, "data", None) else None,
        smoke=not args.no_smoke,
        reporter=logger.info,
    )
    if ok:
        return
    if strict:
        logger.error(f"体检未通过，终止运行（类别 {category.value}）")
        sys.exit(category.exit_code)
    logger.warning("体检存在问题，dev 模式下继续运行（如需严格模式请用 experiment）")


def _run_batch(args, *, mode, seed, logger, repeat=1):
    """运行一个批次，并把 case 级配置校验失败统一归类为 CONFIG 退出。"""
    from tools.runner import run_experiment, CaseConfigError
    config = _load_config(args.config)
    try:
        return run_experiment(config, args.output, mode=mode, base_seed=seed,
                              repeat=repeat, reporter=logger.info)
    except CaseConfigError as exc:
        logger.error(f"[{Category.CONFIG.value}] {exc}")
        logger.error(f"case 级配置校验未通过，终止运行（类别 {Category.CONFIG.value}）")
        sys.exit(Category.CONFIG.exit_code)


def cmd_dev(args) -> int:
    logger = setup_logger("cli.dev")
    logger.info("运行方式: dev（日常开发，单 case 快跑）")
    seed = args.seed  # dev 默认不强制种子（可为 None）
    _preflight(args, strict=False, logger=logger)
    _run_batch(args, mode="dev", seed=seed, logger=logger)
    return 0


def cmd_experiment(args) -> int:
    logger = setup_logger("cli.experiment")
    logger.info("运行方式: experiment（批量实验，面向复现）")
    # 实验必须可复现：种子必填，缺省回落到 DEFAULT_SEED。
    seed = args.seed if args.seed is not None else DEFAULT_SEED
    _preflight(args, strict=True, logger=logger)
    results = _run_batch(args, mode="experiment", seed=seed, logger=logger)
    logger.info(f"实验结束，共 {len(results)} 个 case，产物与清单已落盘，"
                f"可用 `python -m cli compare` 跨机器比对")
    return 0


def cmd_benchmark(args) -> int:
    logger = setup_logger("cli.benchmark")
    logger.info(f"运行方式: benchmark（性能基准，repeat={args.repeat}）")
    seed = args.seed if args.seed is not None else DEFAULT_SEED
    _preflight(args, strict=True, logger=logger)
    _run_batch(args, mode="benchmark", seed=seed, logger=logger, repeat=args.repeat)
    return 0


def cmd_test(args) -> int:
    import pytest
    argv = ["tests/", "-v", "--tb=short"]
    if args.cov:
        argv += ["--cov=.", "--cov-report=term-missing"]
    return pytest.main(argv)


def cmd_doctor(args) -> int:
    logger = setup_logger("cli.doctor")
    ok, category = run_diagnostics(
        config_path=Path(args.config) if args.config else None,
        output_dir=Path(args.output),
        data_path=Path(args.data) if getattr(args, "data", None) else None,
        smoke=not args.no_smoke,
        reporter=logger.info,
    )
    if args.manifest:
        import json
        logger.info("环境指纹:\n" + json.dumps(
            collect_env_manifest(), indent=2, ensure_ascii=False))
    return 0 if ok else category.exit_code


def cmd_compare(args) -> int:
    from tools.compare import compare_manifests, format_report
    logger = setup_logger("cli.compare")
    verdict, details = compare_manifests(args.left, args.right)
    logger.info("\n" + format_report(verdict, details))
    return verdict.exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli",
        description="计算光刻仿真框架统一入口：区分 dev / experiment / benchmark 三种运行方式",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p, *, default_output):
        p.add_argument("--config", default=None, help="配置文件路径 (YAML/JSON)")
        p.add_argument("--output", default=default_output, help="结果输出目录")
        p.add_argument("--seed", type=int, default=None, help="随机种子（复现用）")
        p.add_argument("--data", default=None, help="外部输入数据路径（可选）")
        p.add_argument("--no-smoke", action="store_true", help="跳过核心链路冒烟测试")

    p_dev = sub.add_parser("dev", help="日常开发：快跑，体检为软告警")
    add_common(p_dev, default_output="results/dev")
    p_dev.set_defaults(func=cmd_dev)

    p_exp = sub.add_parser("experiment", help="批量实验：强制体检 + 固定种子 + 落盘清单")
    add_common(p_exp, default_output="results/experiment")
    p_exp.set_defaults(func=cmd_experiment)

    p_bench = sub.add_parser("benchmark", help="性能基准测试")
    add_common(p_bench, default_output="results/benchmark")
    p_bench.add_argument("--repeat", type=int, default=5,
                         help="每个 case 的重复计时次数（默认 5）")
    p_bench.set_defaults(func=cmd_benchmark)

    p_test = sub.add_parser("test", help="运行单元测试")
    p_test.add_argument("--cov", action="store_true", help="输出测试覆盖率")
    p_test.set_defaults(func=cmd_test)

    p_doc = sub.add_parser("doctor", help="仅体检：环境/配置/数据/运行时 分层排障")
    add_common(p_doc, default_output="results")
    p_doc.add_argument("--manifest", action="store_true", help="额外打印环境指纹")
    p_doc.set_defaults(func=cmd_doctor)

    p_cmp = sub.add_parser("compare",
                           help="比对两份运行清单，判断差异属 配置/环境/代码")
    p_cmp.add_argument("left", help="清单文件或其所在目录")
    p_cmp.add_argument("right", help="清单文件或其所在目录")
    p_cmp.set_defaults(func=cmd_compare)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
