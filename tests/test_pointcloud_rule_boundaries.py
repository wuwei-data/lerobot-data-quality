# -*- coding: utf-8 -*-
"""点云规则边界分支的回归测试。

覆盖度缺口集中在「早退分支」：空帧、单点、半径为 0、边界缺失、全在界外。
这些分支平时不跑，出事时决定规则是「安静跳过」还是「整帧误报」，所以单独钉住。
"""

from __future__ import annotations

import numpy as np
import pytest

from pipeline.pointcloud.context import PointCloudContext
from pipeline.pointcloud.rules import (
    _pairwise_counts,
    color_bad_ratio,
    duplicate_ratio,
    locate,
    neighbor_counts,
    outlier_mask,
    outlier_ratio,
    outside_ratio,
    unique_coords,
)


def _ctx(**overrides) -> PointCloudContext:
    base = dict(
        feature_key="pc", dim=3, expected_points=None, config={}, min_points=16,
        sparse_ratio=0.02, duplicate_decimals=4, max_duplicate_ratio=0.05,
        outlier_radius=0.1, outlier_min_neighbors=2, max_outlier_ratio=0.1,
        max_outside_ratio=0.05, workspace_lower=None, workspace_upper=None,
        color_scale=1.0, color_max_bad_ratio=0.01, temporal_abs_jump=0.05,
        temporal_mad_k=6.0, max_repair_ratio=0.35, jitter_ratio=0.005, resolved={},
    )
    base.update(overrides)
    return PointCloudContext(**base)


def _line(n: int, spacing: float = 0.01) -> np.ndarray:
    return np.stack([np.arange(n) * spacing, np.zeros(n), np.zeros(n)], axis=1)


def test_pairwise_counts_matches_hash_implementation():
    """兜底实现必须与体素哈希版本逐点一致，否则稀疏/超密帧会给出两套结论。"""
    coords = _line(64)
    assert np.array_equal(_pairwise_counts(coords, 0.03), neighbor_counts(coords, 0.03))
    assert np.array_equal(_pairwise_counts(_line(1), 0.03), np.zeros(1, dtype=np.int32))


def test_outlier_mask_short_circuits():
    assert not outlier_mask(np.zeros((0, 3)), 0.1, 2).any()
    assert not outlier_mask(_line(1), 0.1, 2).any()
    # 半径 0 不该把整帧判成离群（那会让一个配置错误变成全量报警）
    assert not outlier_mask(_line(16), 0.0, 2).any()


def test_outlier_ratio_short_circuits():
    assert outlier_ratio(np.zeros((1, 3)), 0.1, 2) == 0.0
    assert outlier_ratio(_line(16), 0.0, 2) == 0.0


def test_unique_coords_keeps_single_point_and_dedups():
    single = _line(1)
    assert np.array_equal(unique_coords(single, 4), single)
    assert len(unique_coords(_line(4), 4)) == 4
    stacked = np.concatenate([_line(4), _line(4)])
    assert len(unique_coords(stacked, 4)) == 4


def test_locate_empty_frame_is_origin():
    assert np.array_equal(locate(np.zeros((0, 3)), _ctx()), np.zeros(3))


def test_locate_prefers_inside_points_but_falls_back_when_mostly_outside():
    ctx = _ctx(workspace_lower=np.array([-1.0, -1.0, -1.0]),
               workspace_upper=np.array([1.0, 1.0, 1.0]))
    inside = _line(10)
    assert np.allclose(locate(inside, ctx), np.median(inside, axis=0))

    # 多数点已在界外：不能就地抹平，应退回全点中位，交给时间规则捕获
    drifted = inside + np.array([5.0, 0.0, 0.0])
    assert locate(drifted, ctx)[0] > 1.0


def test_duplicate_ratio_bounds():
    assert duplicate_ratio(_line(1), 4) == 0.0
    assert duplicate_ratio(np.zeros((8, 3)), 4) == pytest.approx(0.875)


def test_outside_ratio_bounds():
    coords = _line(4)
    assert outside_ratio(np.zeros((0, 3)), coords[0], coords[-1]) == 0.0
    lower = np.array([-1.0, -1.0, -1.0])
    upper = np.array([0.015, 1.0, 1.0])
    assert outside_ratio(coords, lower, upper) == pytest.approx(0.5)


def test_color_bad_ratio_bounds():
    assert color_bad_ratio(np.zeros((0, 3)), 1.0) == 0.0
    colors = np.array([[0.5, 0.5, 0.5], [-0.1, 0.5, 0.5],
                       [1.5, 0.5, 0.5], [np.nan, 0.5, 0.5]])
    assert color_bad_ratio(colors, 1.0) == pytest.approx(0.75)
