"""逐 episode 数据质检。

阈值自适应：帧数区间、action 跳变阈值由数据集自身分布（median + k·MAD）推导，
配置里的 abs_floor / floor 只是安全下限——不同机器人的关节单位不同，绝对阈值
必然误报。异常按 error / warning / info 分级，处置由 policy 层决定；可修项
（时间戳错乱、首尾 NaN 等）在 details 里带修复参数交 cleaner 执行。视频探针
优先读容器元数据，必要时才解码。

规则清单见 validator.types.RULES；类型在 types，探针在 probes，数据集级上下文在 context，
逐条规则在 rules；逐 episode 的共享实现（内存 / 流式 / 多进程共用）在 _core。
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from ..config import cfg_get, load_config
from ..loader import ACTION_KEY, DEFAULT_DATA_PATH, STATE_KEY, LeRobotDatasetView
from ._core import (
    _corrupted_episode_map,
    _refresh_duplicate,
    _run_video_checks,
    _task_label_from_episode,
    _validate_non_video,
)
from .context import DatasetContext
from .probes import FFMPEG, FFPROBE, probe_video_frames
from .physics import apply_systemic_guard, check_physics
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
from .types import (
    RULE_MAP,
    RULE_ORDER,
    SEVERITY_ORDER,
    DatasetIssue,
    EpisodeResult,
    ValidationResult,
)

LOG = logging.getLogger(__name__)

__all__ = [
    "DatasetIssue",
    "EpisodeResult",
    "RULE_MAP",
    "RULE_ORDER",
    "SEVERITY_ORDER",
    "ValidationResult",
    "probe_video_frames",
    "validate_dataset",
]


# 主入口
def validate_dataset(
    dataset: LeRobotDatasetView,
    config: dict[str, Any] | None = None,
    *,
    prior: Mapping[int, EpisodeResult] | None = None,
    only: Iterable[int] | None = None,
    streaming: bool = False,
    workers: int = 1,
) -> ValidationResult:
    """逐 episode 质检。

    Args:
        prior: 上一次的结论；增量模式下未变更的 episode 直接复用，避免重复视频探针。
        only: 只重新质检这些 episode，其余使用 prior；None 表示全部重检。
        streaming: 按 parquet 文件分片扫描，不在内存里保留整张逐帧表（大数据集用）。
        workers: >1 时用 ProcessPoolExecutor 并行跑非视频规则（worker 为纯函数，
            结论统一由主进程归并，写盘仍只在主进程；串行行为保持不变）。
    """
    if streaming:
        from .streaming import validate_dataset_streaming

        # 非标准字段名：data 缺少 episode_index 时流式无法按 episode 分组。
        # 回退内存模式，由「meta 中存在但读不到帧」的兜底统一标 episode_read_error，报告照常生成。
        if dataset.data_columns and "episode_index" not in dataset.data_columns:
            LOG.warning("data/*.parquet 缺少 episode_index 列，无法流式按 episode 分组，回退内存模式")
        else:
            return validate_dataset_streaming(dataset, config, prior=prior, only=only)

    config = config or load_config(robot_type=dataset.info.get("robot_type"))
    skipped: dict[str, str] = {}
    ctx = DatasetContext.build(dataset, config, skipped)

    results: dict[int, EpisodeResult] = {}
    reused = 0
    blank_enabled = bool(cfg_get(config, "blank_video.enabled", True)) and FFMPEG is not None
    if not blank_enabled:
        skipped["blank_video"] = "未找到 ffmpeg 或已禁用视频内容检测"
    precise = bool(cfg_get(config, "probe.precise", False))
    if not FFPROBE:
        skipped["frame_mismatch"] = "未找到 ffprobe，跳过视频帧对齐"
    if not dataset.video_features:
        skipped["frame_mismatch"] = "数据集中没有视频特征（图像逐帧嵌在 parquet 中，无法按视频定位）"
        skipped["blank_video"] = "数据集中没有视频特征"
    if not dataset.locator_available:
        why = ("meta 与 data 的 episode 编号空间不一致且无法可靠映射，"
               "视频窗口与任务无法定位——属「不可评估」，非数据异常")
        skipped["frame_mismatch"] = why
        skipped["missing_task"] = why

    cameras = dataset.video_features[: int(cfg_get(config, "probe.max_cameras", 3))]
    max_probes = int(cfg_get(config, "blank_video.max_probes", 400))
    revalidate = None if only is None else {int(ep) for ep in only}

    # 第一阶段：非视频规则 + 决定哪些 episode 需要复用历史结论
    # 全部数据文件损坏时 frames 连列都没有：迭代为空，episode 由 missing_eps 兜底标 episode_read_error
    frame_groups = (
        dataset.frames.groupby("episode_index", sort=True)
        if "episode_index" in dataset.frames.columns
        else iter(())
    )
    pending_video: list[tuple[EpisodeResult, int, bool]] = []
    if workers > 1:
        # 多进程分支：worker 是纯函数（只算不写），结论由主进程按 episode 归并，
        # 全局指纹表在 ctx 构建时已预计算，worker 只读，结果与串行逐位一致。
        from ..parallel import run_pool
        from . import parallel as parallel_mod

        recheck: list[tuple[int, pd.DataFrame]] = []
        for ep_index, ep_df in frame_groups:
            ep_index = int(ep_index)
            if revalidate is not None and ep_index not in revalidate and prior and ep_index in prior:
                res = EpisodeResult.from_dict(prior[ep_index].to_dict())
                _refresh_duplicate(res, ep_df, ctx, config)
                results[ep_index] = res
                reused += 1
                continue
            recheck.append((ep_index, ep_df))

        shared = parallel_mod.build_episode_shared(dataset, ctx, config)
        rechecked: list[int] = []
        for ep_index, res, skipped_delta in run_pool(
            recheck,
            parallel_mod.validate_episode_worker,
            shared,
            workers,
            desc="episode 质检",
            unit="ep",
            initializer=parallel_mod.init_episode_worker,
        ):
            for code, why in skipped_delta.items():
                skipped.setdefault(code, why)
            results[ep_index] = res
            rechecked.append(ep_index)

        # blank 探针名额按 episode 升序分配，与串行的 groupby 迭代顺序一致
        for ep_index in sorted(rechecked):
            want_blank = blank_enabled and len(pending_video) < max_probes
            pending_video.append((results[ep_index], ep_index, want_blank))

        # future 完成顺序不确定：按 episode_index 排序重建 dict，
        # 保证下游报告 / 复核队列的顺序与串行逐位一致
        results = dict(sorted(results.items()))
    else:
        for ep_index, ep_df in frame_groups:
            ep_index = int(ep_index)
            if revalidate is not None and ep_index not in revalidate and prior and ep_index in prior:
                res = EpisodeResult.from_dict(prior[ep_index].to_dict())
                _refresh_duplicate(res, ep_df, ctx, config)
                results[ep_index] = res
                reused += 1
                continue

            try:
                res = _validate_non_video(ep_df, ep_index, dataset, ctx, config, skipped)
            except Exception as exc:  # noqa: BLE001 - 毒数据防冲击：单 episode 失败不中断整体
                LOG.exception("episode %d 质检过程异常，已标记 episode_read_error 并跳过", ep_index)
                res = EpisodeResult(episode_index=ep_index, frame_count=int(len(ep_df)))
                res.add("episode_read_error", error=str(exc))
            results[ep_index] = res
            want_blank = blank_enabled and len(pending_video) < max_probes
            pending_video.append((res, ep_index, want_blank))

    # 损坏文件 / 行缺失兜底：meta 中存在但没读到任何帧的 episode 不参与逐帧规则，
    # 直接标记 episode_read_error 进入处置流程（severity=error，默认 drop/review）
    missing_eps = [ep for ep in dataset.episode_indices if ep not in results]
    # episode_indices 已统一到 data 侧；原生编号空间下 meta 有、data 没有的
    # episode 不会出现在其中，必须单独补回来，否则损坏分片会被静默忽略。
    missing_eps += [ep for ep in dataset.meta_only_episode_indices if ep not in results]
    missing_eps = sorted(set(missing_eps))
    if missing_eps:
        corrupted_map = _corrupted_episode_map(dataset)
        for ep_index in missing_eps:
            info = corrupted_map.get(ep_index) or {}
            res = EpisodeResult(episode_index=ep_index, frame_count=0)
            res.add("episode_read_error",
                    file=info.get("file"),
                    error=info.get("error") or "meta/episodes 中存在但没有任何数据行")
            results[ep_index] = res
        results = dict(sorted(results.items()))
        LOG.error("%d 个 episode 因数据损坏/缺失无法质检: %s", len(missing_eps), missing_eps)

    # 第二阶段：视频探针（进程等待为主，但有界并发；机械盘上默认只开 2 路）
    _run_video_checks(pending_video, dataset, cameras, precise, config)

    if reused:
        LOG.info("增量质检：复用 %d 个 episode 的历史结论，重检 %d 个", reused, len(results) - reused)

    result = ValidationResult(
        total_episodes=len(results),
        results=results,
        config=config,
        fps=dataset.fps,
        dataset_root=str(dataset.root),
        resolved_thresholds=ctx.resolved,
        dataset_issues=ctx.issues,
        skipped_checks=skipped,
        probe_available=bool(FFPROBE),
    )
    apply_systemic_guard(result, config)
    sev = result.severity_summary()
    LOG.info(
        "质检完成：%d 个 episode，正常 %d / 异常 %d（error %d, warning %d, info %d）",
        result.total_episodes, result.valid_episodes, len(result.invalid_episodes),
        sev.get("error", 0), sev.get("warning", 0), sev.get("info", 0),
    )
    return result
