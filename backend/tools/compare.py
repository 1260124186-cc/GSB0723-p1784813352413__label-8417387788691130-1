# -*- coding: utf-8 -*-
"""
清单比对工具 (manifest compare)

两台机器对结果时，不再靠肉眼 diff。本模块读取两侧的 run_manifest.json，
自动分层比对并给出结论：

  - 配置指纹 (config_hash) 是否一致  -> 不一致说明用了不同参数，属 CONFIG 差异
  - 依赖版本 / Python / 平台 / 线程数 -> 不一致属 ENV 差异（最常见的复现杀手）
  - 代码版本 (git_revision)           -> 不一致说明代码变了

结论用退出码表达，便于脚本/CI 判断；人只需看一句话总结。
"""

import json
import logging
from pathlib import Path
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


class CompareVerdict(str, Enum):
    """比对结论。"""
    IDENTICAL = "IDENTICAL"        # 配置/环境/代码全一致，结果理应可复现
    ENV_DIFF = "ENV_DIFF"          # 环境（依赖/平台/线程）不同
    CONFIG_DIFF = "CONFIG_DIFF"    # 配置不同
    CODE_DIFF = "CODE_DIFF"        # 代码版本不同

    @property
    def exit_code(self) -> int:
        return {
            CompareVerdict.IDENTICAL: 0,
            CompareVerdict.CONFIG_DIFF: 20,   # 与 doctor 的 CONFIG 对齐
            CompareVerdict.ENV_DIFF: 10,      # 与 doctor 的 ENV 对齐
            CompareVerdict.CODE_DIFF: 50,
        }[self]


def _load(path: Union[str, Path]) -> Dict[str, Any]:
    path = Path(path)
    if path.is_dir():
        path = path / "run_manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"清单文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _diff_packages(a: Dict[str, str], b: Dict[str, str]) -> List[str]:
    diffs = []
    for pkg in sorted(set(a) | set(b)):
        va, vb = a.get(pkg, "MISSING"), b.get(pkg, "MISSING")
        if va != vb:
            diffs.append(f"{pkg}: {va} != {vb}")
    return diffs


def compare_manifests(left: Union[str, Path],
                      right: Union[str, Path]) -> Tuple[CompareVerdict, List[str]]:
    """
    比对两份运行清单。

    Returns:
        (结论, 差异明细列表)。差异按 CONFIG -> CODE -> ENV 的优先级归因，
        返回的 verdict 取优先级最高的那一类（配置差异最该先排查）。
    """
    m_left, m_right = _load(left), _load(right)
    env_l = m_left.get("environment", {})
    env_r = m_right.get("environment", {})

    details: List[str] = []
    verdicts: List[CompareVerdict] = []

    # 1. 配置
    if m_left.get("config_hash") != m_right.get("config_hash"):
        verdicts.append(CompareVerdict.CONFIG_DIFF)
        details.append(
            f"[CONFIG] 配置指纹不同: {m_left.get('config_hash')} != {m_right.get('config_hash')}")
    if m_left.get("seed") != m_right.get("seed"):
        details.append(f"[CONFIG] 种子不同: {m_left.get('seed')} != {m_right.get('seed')}")
        if CompareVerdict.CONFIG_DIFF not in verdicts:
            verdicts.append(CompareVerdict.CONFIG_DIFF)

    # 2. 代码版本
    if env_l.get("git_revision") != env_r.get("git_revision"):
        verdicts.append(CompareVerdict.CODE_DIFF)
        details.append(
            f"[CODE] 代码版本不同: {env_l.get('git_revision')} != {env_r.get('git_revision')}")

    # 3. 环境
    for field_name, label in (("python_version", "Python"),
                              ("platform", "平台"),
                              ("machine", "架构")):
        if env_l.get(field_name) != env_r.get(field_name):
            verdicts.append(CompareVerdict.ENV_DIFF)
            details.append(
                f"[ENV] {label}不同: {env_l.get(field_name)} != {env_r.get(field_name)}")

    pkg_diffs = _diff_packages(env_l.get("packages", {}), env_r.get("packages", {}))
    if pkg_diffs:
        verdicts.append(CompareVerdict.ENV_DIFF)
        details.extend(f"[ENV] 依赖版本 {d}" for d in pkg_diffs)

    if env_l.get("thread_env") != env_r.get("thread_env"):
        verdicts.append(CompareVerdict.ENV_DIFF)
        details.append("[ENV] 线程数环境变量不同（可能导致浮点归约差异）")

    if not verdicts:
        return CompareVerdict.IDENTICAL, []

    # 归因优先级：配置 > 代码 > 环境
    for verdict in (CompareVerdict.CONFIG_DIFF, CompareVerdict.CODE_DIFF,
                    CompareVerdict.ENV_DIFF):
        if verdict in verdicts:
            return verdict, details

    return CompareVerdict.ENV_DIFF, details


def format_report(verdict: CompareVerdict, details: List[str]) -> str:
    """生成人类可读的一段式结论。"""
    lines = ["=" * 60, "运行清单比对", "=" * 60]
    if verdict == CompareVerdict.IDENTICAL:
        lines.append("结论: 两侧配置 / 环境 / 代码版本一致，结果应当可复现。")
        lines.append("      若数值仍有差异，请检查是否指定了相同 --seed。")
    else:
        lines.append(f"结论: 存在差异，首要类别 = [{verdict.value}]")
        lines.append("差异明细:")
        lines.extend(f"  - {d}" for d in details)
    lines.append("=" * 60)
    return "\n".join(lines)
