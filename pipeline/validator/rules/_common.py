# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""检查规则的公共基础：数值矩阵化、帧标签、NaN/Inf 有限性检查。"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ...config import cfg_get
from ..types import EpisodeResult

LOG = logging.getLogger(__name__)


# 数值类检查
def check_finite(
    arr: np.ndarray, code: str, res: EpisodeResult, frame_col: np.ndarray | None, config: dict[str, Any]
) -> None:
    nan_mask = np.isnan(arr)
    inf_mask = np.isinf(arr)
    if not nan_mask.any() and not inf_mask.any():
        return
    bad = np.where(nan_mask.any(axis=1) | inf_mask.any(axis=1))[0]
    dims = np.where(nan_mask.any(axis=0) | inf_mask.any(axis=0))[0]
    n = arr.shape[0]

    # 边界坏帧 → 优先裁剪而不是整条丢弃（真实业务最常见的「可修」场景）
    is_bad = np.zeros(n, dtype=bool)
    is_bad[bad] = True
    head = 0
    while head < n and is_bad[head]:
        head += 1
    tail = 0
    while tail < n - head and is_bad[n - 1 - tail]:
        tail += 1
    boundary_only = int(bad.size) > 0 and (head + tail) == int(bad.size)
    max_ratio = float(cfg_get(config, "boundary_trim.max_ratio", 0.25))
    trimmable = (
        boundary_only
        and bool(cfg_get(config, "boundary_trim.enabled", True))
        and n > 0
        and max(head, tail) / n <= max_ratio
        and (head + tail) < n
    )

    res.add(
        code,
        nan_count=int(nan_mask.sum()),
        inf_count=int(inf_mask.sum()),
        affected_frames=int(bad.size),
        affected_dims=[int(d) for d in dims[:5]],
        first_bad_frames=_frame_labels(frame_col, bad, 5),
        boundary_only=bool(boundary_only),
        head_frames=int(head) if boundary_only else 0,
        tail_frames=int(tail) if boundary_only else 0,
        trimmable=bool(trimmable),
        note="坏帧集中在首尾，可裁剪保留" if trimmable else "坏帧在序列中段，无法裁剪修复",
    )


def _quaternion_dim_mask(dim_names: list[str] | None, dim: int) -> np.ndarray | None:
    """按特征维度名识别四元数维度。

    返回长度 dim 的布尔掩码；维度名缺失（元数据不可用）时返回 None，
    调用方据此回退到数值启发式。名字存在但不含四元数时返回全 False，
    表示「这些维度不是四元数，q≡-q 不适用」。
    """
    if not dim_names or len(dim_names) < dim:
        return None
    names = [str(n).strip().lower() for n in dim_names[:dim]]
    mask = np.zeros(dim, dtype=bool)
    for i, name in enumerate(names):
        if "quat" in name or "orient" in name:
            mask[i] = True
    # 同前缀的 x/y/z/w 四连也视为一个四元数组（如 pose.x / pose.y / pose.z / pose.w）
    for i in range(dim - 3):
        parts = [
            n.rsplit(".", 1) if "." in n else (n.rsplit("_", 1) if "_" in n else [n, n])
            for n in names[i:i + 4]
        ]
        if len({p[0] for p in parts}) == 1 and {p[-1] for p in parts} == {"x", "y", "z", "w"}:
            mask[i:i + 4] = True
    return mask


# 小工具
def as_matrix(series: pd.Series, res: EpisodeResult, code: str) -> np.ndarray | None:
    try:
        arr = np.asarray(series.to_list(), dtype=float)
    except (TypeError, ValueError):
        res.add(code, error="字段无法解析为数值矩阵（dtype/长度不一致）")
        return None
    if arr.ndim == 0:
        return None
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    return arr


def frame_column(ep_df: pd.DataFrame) -> np.ndarray | None:
    if "frame_index" in ep_df.columns:
        return pd.to_numeric(ep_df["frame_index"], errors="coerce").to_numpy()
    return None


def _frame_labels(frame_col: np.ndarray | None, positions: np.ndarray, limit: int) -> list[int]:
    vals = frame_col[positions] if frame_col is not None else positions
    finite = np.asarray(vals, dtype=float)
    finite = finite[np.isfinite(finite)]
    return [int(v) for v in finite[:limit]]