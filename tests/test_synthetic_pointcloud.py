# -*- coding: utf-8 -*-
"""合成点云生成器的回归测试。

守住一个具体退化：``sparse`` 缺陷抽稀过度时，点数会掉到 ``min_points`` 以下，
规则先报 ``pc_empty_or_sparse``，离群规则根本没机会命中——基准就测不到它该测的东西。
"""

from __future__ import annotations

import collections
from pathlib import Path

import pytest

from benchmarks.make_synthetic_pointcloud import make
from pipeline.config import load_config
from pipeline.pointcloud import validate_pointcloud_dataset


def _reasons(root: Path) -> collections.Counter:
    view = validate_pointcloud_dataset(root, load_config(), workers=1)
    return collections.Counter(
        reason for result in view.results.values() for reason in result.reasons)


@pytest.mark.parametrize("points", [256, 512])
def test_sparse_injection_reaches_outlier_rule(tmp_path: Path, points: int):
    root = tmp_path / f"pc{points}"
    make(root, frames=32, points=points, episodes=1,
         defect_ratio=0.5, spacing=0.02, seed=0)

    reasons = _reasons(root)

    assert reasons["pc_outliers"] > 0          # 稀疏帧必须由离群规则接住
    assert reasons["pc_empty_or_sparse"] == 0  # 不能退化成「点太少」
    assert reasons["pc_duplicate"] > 0         # 缺陷轮转本身没坏


def test_clean_baseline_has_no_outlier_alarm(tmp_path: Path):
    root = tmp_path / "clean"
    make(root, frames=16, points=256, episodes=1,
         defect_ratio=0.0, spacing=0.02, seed=1)

    assert _reasons(root).get("pc_outliers", 0) == 0
