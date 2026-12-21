# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""数值/统计类规则：空转、关节限位、重复入库、帧数区间、时间戳单调性。"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd

from ...config import cfg_get
from ..context import DatasetContext, scale_frames
from ...loader import LeRobotDatasetView
from ..types import EpisodeResult


def check_static(
    arr: np.ndarray,
    kind: str,
    res: EpisodeResult,
    config: dict[str, Any],
    fps: float | None = None,
) -> None:
    """空转检测：整条序列几乎无变化 → 机器人没真正执行任务。"""
    if not cfg_get(config, "static_episode.enabled", True):
        return
    min_frames = scale_frames(int(cfg_get(config, "static_episode.min_frames_checked", 5)), config, fps)
    if arr.shape[0] < min_frames:
        return
    finite = arr[np.isfinite(arr).all(axis=1)]
    if finite.shape[0] < 2:
        return
    std = float(np.mean(np.std(finite, axis=0)))
    thr = float(cfg_get(config, f"static_episode.{kind}_std_threshold", 1e-3))
    if std > thr:
        return
    detail = res.details.setdefault("static_episode", {})
    detail[f"{kind}_std"] = round(std, 6)
    detail["threshold"] = thr
    detail["note"] = "该 episode 数值几乎无变化，疑似未执行任务"
    if "static_episode" not in res.reasons:
        res.reasons.append("static_episode")


def check_joint_limits(
    arr: np.ndarray, res: EpisodeResult, config: dict[str, Any], dataset: LeRobotDatasetView
) -> None:
    if not cfg_get(config, "joint_limits.enabled", False):
        return
    lower = cfg_get(config, "joint_limits.lower")
    upper = cfg_get(config, "joint_limits.upper")
    if not lower or not upper:
        return
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    dim = min(arr.shape[1], lo.size, hi.size)
    if dim == 0:
        return
    tol = float(cfg_get(config, "joint_limits.tolerance", 1e-6))
    finite = arr[:, :dim]
    with np.errstate(invalid="ignore"):
        below = finite < (lo[:dim] - tol)
        above = finite > (hi[:dim] + tol)
    if not below.any() and not above.any():
        return
    # 配置限位长度可以大于 info 声明的关节名数量（数据列比 info 宽是野外常见情况），
    # 越界维度按 dim_N 兜底，不能让报错路径自己 IndexError。
    names = list(dataset.joint_names)
    res.add(
        "joint_limit_violation",
        violation_count=int(below.sum() + above.sum()),
        dims=[int(d) for d in np.where((below | above).any(axis=0))[0]],
        joint_names=[
            names[d] if d < len(names) else f"dim_{d}"
            for d in range(dim) if (below | above)[:, d].any()
        ][:5],
    )


def check_duplicate(res: EpisodeResult, arr: np.ndarray, ctx: DatasetContext, config: dict[str, Any]) -> None:
    """同一条轨迹被重复入库会造成分布失衡。用 action 序列量化指纹识别。"""
    if not cfg_get(config, "duplicate_episode.enabled", True):
        return
    decimals = int(cfg_get(config, "duplicate_episode.quantize_decimals", 3))
    quantized = np.round(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), decimals).astype(np.float32)
    fingerprint = hashlib.sha1(quantized.tobytes()).hexdigest()[:16]
    first = ctx.fingerprints.get(fingerprint)
    if first is None:
        ctx.fingerprints[fingerprint] = res.episode_index
        return
    if first == res.episode_index:
        return
    res.add("duplicate_episode", duplicate_of=int(first), fingerprint=fingerprint,
            note=f"与 ep {first} 的 action 轨迹完全一致")


# 结构类检查
def check_frame_count(res: EpisodeResult, bounds: dict[str, Any], config: dict[str, Any]) -> None:
    """帧数区间检查。

    方向决定严重度：过短降为 warning 交人工复核——任务步数本就少的合法数据
    （如 LIBERO）容易被自适应下限误杀；过长默认 error。仅当上限来自 auto
    自适应推导时，界外 1.5 倍以内降 warning——跨任务池化的上限会让长任务集
    的合法尾部贴边；manual / fixed 是显式硬边界，不降级。
    """
    n = res.frame_count
    low, high = int(bounds["min"]), int(bounds["max"])
    if low <= n <= high:
        return
    too_short = n < low
    exceed_ratio = (n / high) if high > 0 else float("inf")
    downgrade_ratio = float(cfg_get(config, "frame_count.downgrade_ratio", 1.5))
    # 只在 auto 推导区间上做边际降级：manual 的 min/max 是用户显式业务硬约束，
    # 不因统计口径被悄悄放宽；fixed 同理保持硬边界。
    marginal_long = (
        str(bounds.get("mode", "auto")) == "auto"
        and not too_short
        and exceed_ratio < downgrade_ratio
    )
    res.add(
        "frame_count_abnormal",
        severity="warning" if (too_short or marginal_long) else None,
        frame_count=n,
        min_allowed=low,
        max_allowed=high,
        direction="too_few" if too_short else "too_many",
        direction_label="过短" if too_short else "过长",
        exceed_ratio=round(exceed_ratio, 4),
        how_derived=f"median={bounds.get('median')} mad={bounds.get('mad')} mode={bounds.get('mode')}",
    )


def check_timestamp(ep_df: pd.DataFrame, res: EpisodeResult, config: dict[str, Any], fps: float) -> None:
    if "timestamp" not in ep_df.columns:
        res.add("timestamp_not_monotonic", reason="缺少 timestamp 列")
        return
    ts = pd.to_numeric(ep_df["timestamp"], errors="coerce").to_numpy(dtype=float)
    if np.isnan(ts).any():
        res.add("timestamp_not_monotonic", reason="timestamp 含 NaN",
                frames=[int(b) for b in np.where(np.isnan(ts))[0][:5]])
        return
    if ts.size < 2:
        return
    diffs = np.diff(ts)
    bad = np.where(diffs <= 0)[0]
    if bad.size:
        res.add(
            "timestamp_not_monotonic",
            reason="非严格递增",
            violations=int(bad.size),
            repair_hint="可用 frame_index/fps 重建时间轴",
            examples=[
                {"prev": round(float(ts[i]), 6), "next": round(float(ts[i + 1]), 6), "delta": round(float(diffs[i]), 6)}
                for i in bad[:5]
            ],
        )
        return

    # 步长偏离：掉帧/抖动，仅记录（info），不阻断
    expected = 1.0 / fps if fps else 0.0
    if expected <= 0:
        return
    ratio_tol = float(cfg_get(config, "timestamp.step_tolerance_ratio", 0.25))
    deviations = np.abs(diffs - expected) > ratio_tol * expected
    if deviations.any():
        res.add(
            "timestamp_step_deviation",
            reason="步长偏离 1/fps",
            affected_frames=int(deviations.sum()),
            expected_step=round(expected, 6),
            examples=[{"frame": int(i), "delta": round(float(diffs[i]), 6)}
                      for i in np.where(deviations)[0][:5]],
        )