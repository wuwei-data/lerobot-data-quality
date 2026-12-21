# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""validator 的逐 episode 共享核心实现。

streaming（流式）与 parallel（多进程 worker）都需要复用内存模式的逐 episode
规则实现。这些函数原先定义在包 ``__init__`` 里，靠延迟导入打破循环引用，
使 ``__init__`` 沦为私有符号交换所。此处把它们下沉为独立模块，``__init__``、
streaming、parallel 统一从本模块导入，依赖单向、无环。

本模块所有符号以下划线开头，属 validator 包内部实现，不对外暴露。
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from ..config import cfg_get
from ..loader import ACTION_KEY, DEFAULT_DATA_PATH, STATE_KEY, LeRobotDatasetView
from .context import DatasetContext
from .physics import check_physics
from .rules import (
    as_matrix,
    check_action_jump,
    check_alignment,
    check_blank_video,
    check_duplicate,
    check_finite,
    check_frame_count,
    check_frame_mismatch,
    check_joint_limits,
    check_meta_consistency,
    check_static,
    check_state_jump,
    check_task,
    check_timestamp,
    frame_column,
)
from .types import EpisodeResult

LOG = logging.getLogger(__name__)


def _corrupted_episode_map(dataset: LeRobotDatasetView) -> dict[int, dict[str, str]]:
    """把 loader 记录的损坏文件映射到受影响的 episode。

    依赖 meta/episodes 的 data/chunk_index、data/file_index 两列 +
    info.json 的 data_path 模板反推文件路径；映射不上时返回空 dict，
    调用方会退回通用错误描述。
    """
    corrupted = getattr(dataset, "corrupted_files", None) or []
    if not corrupted:
        return {}
    by_file = {item["file"]: item for item in corrupted}
    tmpl = dataset.info.get("data_path") or DEFAULT_DATA_PATH
    eps = dataset.episodes
    required = {"episode_index", "data/chunk_index", "data/file_index"}
    if not required <= set(eps.columns):
        return {}
    out: dict[int, dict[str, str]] = {}
    for _, row in eps.iterrows():
        try:
            rel = tmpl.format(
                chunk_index=int(row["data/chunk_index"]),
                file_index=int(row["data/file_index"]),
                episode_index=int(row["episode_index"]),
            )
        except (KeyError, IndexError, ValueError, TypeError):
            continue
        item = by_file.get(str(dataset.root / rel))
        if item is not None:
            out[int(row["episode_index"])] = item
    return out


def _task_label_from_episode(ep_df: pd.DataFrame, dataset: LeRobotDatasetView) -> str:
    """从当前 episode 的帧数据解析任务名。

    流式质检和 precheck 不加载整张逐帧表（``dataset.frames`` 为空），
    但 Pass 2 的每个 episode 切片都带 ``task_index``，从这里查 tasks 映射，
    不依赖整表，也不会再误报 missing_task。
    """
    if "task_index" not in ep_df.columns or ep_df.empty:
        return ""
    vals = pd.to_numeric(ep_df["task_index"], errors="coerce").dropna()
    if vals.empty:
        return ""
    try:
        ti = int(vals.iloc[0])
    except (TypeError, ValueError):
        return ""
    return str(dataset.tasks.get(ti, "")).strip()


def _validate_non_video(
    ep_df: pd.DataFrame,
    ep_index: int,
    dataset: LeRobotDatasetView,
    ctx: DatasetContext,
    config: dict[str, Any],
    skipped: dict[str, str],
) -> EpisodeResult:
    res = EpisodeResult(episode_index=ep_index, frame_count=int(len(ep_df)))
    frame_col = frame_column(ep_df)

    if STATE_KEY in ep_df.columns:
        arr_s = as_matrix(ep_df[STATE_KEY], res, "nan_state")
        if arr_s is not None:
            check_finite(arr_s, "nan_state", res, frame_col, config)
            check_static(arr_s, "state", res, config, dataset.fps)
            check_state_jump(
                arr_s, res, ctx.state_thresholds, config, dataset.fps,
                dim_names=ctx.state_dim_names, diff_ref=ctx.state_diff_ref,
            )
            check_joint_limits(arr_s, res, config, dataset)
            check_physics(arr_s, res, config, dataset.fps, dataset, skipped)
    else:
        skipped.setdefault("nan_state", f"不存在 {STATE_KEY} 列")
        skipped.setdefault("joint_limit_violation", f"不存在 {STATE_KEY} 列")

    if ACTION_KEY in ep_df.columns:
        arr_a = as_matrix(ep_df[ACTION_KEY], res, "nan_action")
        if arr_a is not None:
            check_finite(arr_a, "nan_action", res, frame_col, config)
            check_action_jump(
                arr_a, res, ctx.action_thresholds, config, dataset.fps,
                dim_names=ctx.action_dim_names, diff_ref=ctx.action_diff_ref,
            )
            check_static(arr_a, "action", res, config, dataset.fps)
            check_duplicate(res, arr_a, ctx, config)
    else:
        skipped.setdefault("action_jump", f"不存在 {ACTION_KEY} 列")
        skipped.setdefault("nan_action", f"不存在 {ACTION_KEY} 列")
        skipped.setdefault("duplicate_episode", f"不存在 {ACTION_KEY} 列")
    check_frame_count(res, ctx.frame_bounds, config)
    check_timestamp(ep_df, res, config, dataset.fps)
    check_alignment(ep_df, res, dataset, config, dataset.fps)
    check_meta_consistency(res, ep_index, dataset)
    check_task(
        res, ep_index, dataset,
        task=_task_label_from_episode(ep_df, dataset) or None,
        has_task_index="task_index" in ep_df.columns,
    )
    return res


def _refresh_duplicate(
    res: EpisodeResult, ep_df: pd.DataFrame, ctx: DatasetContext, config: dict[str, Any]
) -> None:
    """复用结论时只重算重复项：它依赖全局，其他 episode 增删会影响判定。"""
    if ACTION_KEY not in ep_df.columns:
        return
    try:
        arr = np.asarray(ep_df[ACTION_KEY].to_list(), dtype=float)
    except (TypeError, ValueError):
        return
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    res.reasons = [code for code in res.reasons if code != "duplicate_episode"]
    res.details.pop("duplicate_episode", None)
    check_duplicate(res, arr, ctx, config)


def _run_video_checks(
    pending: list[tuple[EpisodeResult, int, bool]],
    dataset: LeRobotDatasetView,
    cameras: list[str],
    precise: bool,
    config: dict[str, Any],
) -> None:
    if not pending:
        return
    workers = max(1, int(cfg_get(config, "probe.max_workers", 2)))
    workers = min(workers, len(pending), os.cpu_count() or 1)

    def task(item: tuple[EpisodeResult, int, bool]) -> None:
        res, ep_index, want_blank = item
        # 单 episode 的视频探针异常不能终止整批质检（脏视频元数据/损坏文件常见）
        try:
            check_frame_mismatch(res, ep_index, dataset, cameras, precise, config)
        except Exception as exc:  # noqa: BLE001
            LOG.exception("episode %d 视频帧对齐检查异常，已跳过", ep_index)
            res.add("video_probe_error", severity="info", stage="frame_mismatch", error=str(exc))
        if want_blank:
            try:
                check_blank_video(res, ep_index, dataset, cameras[0] if cameras else None, config)
            except Exception as exc:  # noqa: BLE001
                LOG.exception("episode %d 黑屏检测异常，已跳过", ep_index)
                res.add("video_probe_error", severity="info", stage="blank_video", error=str(exc))

    if workers <= 1:
        for item in pending:
            task(item)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="video-probe") as pool:
        for future in [pool.submit(task, item) for item in pending]:
            future.result()