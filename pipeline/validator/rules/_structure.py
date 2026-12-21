# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""结构/对齐类规则：多模态时间对齐、meta 一致性、视频帧对齐、任务描述。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...config import cfg_get
from ..context import scale_frames
from ...loader import LeRobotDatasetView

from ..types import EpisodeResult


def check_alignment(
    ep_df: pd.DataFrame,
    res: EpisodeResult,
    dataset: LeRobotDatasetView,
    config: dict[str, Any],
    fps: float,
) -> None:
    """多模态对齐：时间戳 ↔ 标称时间轴 ↔ 视频时间窗 ↔ frame_index 连续性。

    逐模态「各自是否合理」由 nan/timestamp/frame_mismatch 规则负责；这里只回答
    一个跨模态问题：它们在时间上是否指向同一段物理时间。
    """
    if not cfg_get(config, "alignment.enabled", True):
        return
    _check_timestamp_drift(ep_df, res, dataset, config, fps)
    _check_video_span(res, dataset, config, fps)
    _check_frame_index_gap(ep_df, res)


def _meta_table(dataset: LeRobotDatasetView) -> pd.DataFrame | None:
    """并行模式下 worker 拿到的是 EpisodeDatasetStub（episodes_meta），串行模式是 episodes。"""
    for attr in ("episodes", "episodes_meta"):
        table = getattr(dataset, attr, None)
        if isinstance(table, pd.DataFrame) and not table.empty:
            return table
    return None


def _video_windows(dataset: LeRobotDatasetView, episode_index: int) -> list[dict[str, Any]]:
    """该 episode 全部 meta 段的相机时间窗 [from, to]（按源文件顺序）。

    多段/双 take 数据集（同一 episode_index 多行 meta，每行自带 length 与窗口）
    必须按段取窗：旧口径只取第一行窗口、拿全集行数去比，会把正常双 take
    系统性误报成 video_span_mismatch / frame_mismatch（29 个 drop 集假阳性
    的根因，复盘见 kaggle_ab/results.md）。没有视频元数据时返回空列表。
    """
    if hasattr(dataset, "episode_segments"):
        segments = dataset.episode_segments(episode_index)
    else:  # 极简替身（测试里的 SimpleNamespace 等只带 episodes 表）
        meta = _meta_table(dataset)
        if meta is None or "episode_index" not in meta.columns:
            return []
        segments = meta[meta["episode_index"] == episode_index]
    if segments.empty or "episode_index" not in segments.columns:
        return []
    windows = []
    for column in segments.columns:
        name = str(column)
        if not (name.startswith("videos/") and name.endswith("/to_timestamp")):
            continue
        camera = name[len("videos/"):-len("/to_timestamp")]
        from_col = f"videos/{camera}/from_timestamp"
        if from_col not in segments.columns:
            continue
        for _, row in segments.iterrows():
            to_ts = row.get(column)
            from_ts = row.get(from_col)
            if pd.isna(to_ts) or pd.isna(from_ts):
                continue
            windows.append({"camera": camera, "from": float(from_ts), "to": float(to_ts)})
    return windows


def _check_timestamp_drift(
    ep_df: pd.DataFrame, res: EpisodeResult, dataset: LeRobotDatasetView,
    config: dict[str, Any], fps: float,
) -> None:
    """state 的首/末时间戳应落在视频时间窗内（位置对不对）。

    长度对不对由 video_span_mismatch 负责；这里只查「起点/终点偏移」，两者互不重叠。
    v3 有两种时间戳约定：timestamp 以 episode 起点为 0（视频窗是文件内绝对时间，无
    可比较位置，直接跳过）；或 timestamp 为文件内全局时间（直接与 from/to 比较）。
    用 ts[0]≈0 区分，否则多 episode 拼接的 mp4 会被整体误报偏移。
    """
    if "timestamp" not in ep_df.columns or res.frame_count < 2:
        return
    ts = pd.to_numeric(ep_df["timestamp"], errors="coerce").to_numpy(dtype=float)
    if np.isnan(ts).any():
        return  # 非单调/含 NaN 已由 timestamp_not_monotonic 记录
    windows = _video_windows(dataset, res.episode_index)
    if not windows:
        return
    tol = float(cfg_get(config, "alignment.timestamp_drift_frames", 2.0)) / float(fps or 1.0)
    first, last = float(ts[0]), float(ts[-1])
    if abs(first) <= tol:
        return  # episode 相对时间轴：绝对位置不可比
    problems = []
    by_camera: dict[str, list[dict[str, Any]]] = {}
    for win in windows:
        by_camera.setdefault(win["camera"], []).append(win)
    for camera, wins in sorted(by_camera.items()):
        wins = sorted(wins, key=lambda w: (w["from"], w["to"]))
        # 多段/双 take：state 的首/末时间戳应分别落在首段起点与末段终点附近；
        # 段与段交界处的对齐由 span/帧数规则按段计量，这里只查两端。
        first_win, last_win = wins[0], wins[-1]
        start_off = first - first_win["from"]
        end_off = last - last_win["to"]
        if abs(start_off) > tol or abs(end_off) > tol:
            problems.append({
                "camera": camera,
                "video_from": round(first_win["from"], 4),
                "video_to": round(last_win["to"], 4),
                "state_first": round(first, 4),
                "state_last": round(last, 4),
                "start_offset_frames": round(start_off * fps, 3),
                "end_offset_frames": round(end_off * fps, 3),
                "segments": len(wins),
            })
    if problems:
        res.add(
            "timestamp_drift",
            tolerance_frames=cfg_get(config, "alignment.timestamp_drift_frames", 2.0),
            cameras=problems,
            repair_hint="可用 frame_index/fps 重建时间轴",
        )


def _check_video_span(
    res: EpisodeResult, dataset: LeRobotDatasetView, config: dict[str, Any], fps: float
) -> None:
    """视频时间窗跨度应与 episode 时长（frame_count/fps）一致。

    多段/双 take episode 按段计量：Σ 各段窗口跨度 ≈ frame_count/fps（旧口径
    拿单段窗口比全集时长，见 _video_windows 的误判复盘）。段内的对不齐仍会被
    本规则按段抓出（每段跨度都进证据）。
    """
    if fps <= 0 or res.frame_count <= 0:
        return
    ratio_tol = float(cfg_get(config, "alignment.video_span_tolerance_ratio", 0.05))
    expected = res.frame_count / float(fps)
    by_camera: dict[str, list[dict[str, Any]]] = {}
    for win in _video_windows(dataset, res.episode_index):
        by_camera.setdefault(win["camera"], []).append(win)
    problems = []
    for camera, wins in sorted(by_camera.items()):
        wins = sorted(wins, key=lambda w: (w["from"], w["to"]))
        if len(wins) == 1:
            win = wins[0]
            span = win["to"] - win["from"]
            if span <= 0:
                problems.append({"camera": camera, "from": round(win["from"], 4),
                                 "to": round(win["to"], 4), "span": round(span, 4)})
                continue
            if abs(span - expected) > ratio_tol * expected:
                problems.append({
                    "camera": camera,
                    "from": round(win["from"], 4),
                    "to": round(win["to"], 4),
                    "span": round(span, 4),
                    "expected_span": round(expected, 4),
                    "deviation": round(span - expected, 4),
                })
            continue
        # 多段：Σ 各段跨度 vs 全集时长（按 take 量计量）
        spans = [w["to"] - w["from"] for w in wins]
        total = sum(spans)
        if total <= 0:
            problems.append({"camera": camera, "segments": len(wins),
                             "span_total": round(total, 4)})
            continue
        if abs(total - expected) > ratio_tol * expected:
            problems.append({
                "camera": camera,
                "segments": len(wins),
                "span_total": round(total, 4),
                "expected_span": round(expected, 4),
                "deviation": round(total - expected, 4),
                "per_segment": [{"from": round(w["from"], 4), "to": round(w["to"], 4),
                                 "span": round(s, 4)} for w, s in zip(wins, spans)],
            })
    if problems:
        res.add("video_span_mismatch", expected_span=round(expected, 4),
                tolerance_ratio=ratio_tol, cameras=problems)


def _check_frame_index_gap(ep_df: pd.DataFrame, res: EpisodeResult) -> None:
    """frame_index 必须是从 0 开始的连续整数：视频按它切窗口，断裂即错位。"""
    if "frame_index" not in ep_df.columns or res.frame_count < 2:
        return
    idx = pd.to_numeric(ep_df["frame_index"], errors="coerce").to_numpy(dtype=float)
    if np.isnan(idx).any():
        return
    expected = np.arange(res.frame_count, dtype=float)
    if np.array_equal(idx, expected):
        return
    gaps = int(np.count_nonzero(idx != expected))
    res.add(
        "frame_index_gap",
        mismatched_frames=gaps,
        first_bad_frame=int(np.argmax(idx != expected)),
        head=[int(v) for v in idx[:5]],
        repair_hint="清洗时按真实行数重建全局索引",
    )


def check_meta_consistency(res: EpisodeResult, ep_index: int, dataset: LeRobotDatasetView) -> None:
    if "length" not in dataset.episodes.columns:
        return
    # 走 view.meta_row 而不是直接比较：两侧编号空间不同时由视图负责换算
    meta_row = getattr(dataset, "meta_row", None)
    if callable(meta_row):
        row_obj = meta_row(ep_index)
        if row_obj is None or pd.isna(row_obj.get("length")):
            return
        try:
            meta_length = int(row_obj["length"])
        except (TypeError, ValueError):
            return
    else:
        row = dataset.episodes.loc[dataset.episodes["episode_index"] == ep_index, "length"]
        if not len(row) or pd.isna(row.iloc[0]):
            return
        try:
            meta_length = int(row.iloc[0])
        except (TypeError, ValueError):
            return
    if meta_length != res.frame_count:
        res.add(
            "meta_index_inconsistent",
            reason="meta length 与 parquet 行数不一致",
            meta_length=meta_length,
            rows=res.frame_count,
            diff=res.frame_count - meta_length,
        )


def check_frame_mismatch(
    res: EpisodeResult, ep_index: int, dataset: LeRobotDatasetView,
    cameras: list[str], precise: bool, config: dict[str, Any],
) -> None:
    # 运行时从 rules 包取探针：保持与拆分前相同的可注入语义（测试可 monkeypatch rules.probe_video_frames/FFPROBE）
    from . import FFPROBE as _ffprobe, probe_video_frames as _probe_video_frames
    if not _ffprobe:
        return
    # 编号空间对不上时，meta 里根本没有该 episode 的视频窗口 → 定位必然失败。
    # 这属于「不可评估」，不是数据异常；报成 error 会让整批数据被误删。
    if not dataset.locator_available:
        return
    # 视频帧容差按 30Hz 标定，高帧率采样下应同步放大，否则几帧的正常编码偏差会被误报
    tol = scale_frames(int(cfg_get(config, "video_frame_tolerance", 1)), config, dataset.fps)
    problems: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []

    for cam in cameras:
        # require_exists=False：先拿到候选路径，才能把「文件不存在」（数据缺陷）
        # 与「meta 无定位信息」（不可评估）分开报。多段/双 take 每段一项。
        if hasattr(dataset, "video_locations"):
            locs = dataset.video_locations(cam, ep_index, require_exists=False)
        else:  # 极简替身（测试桩）只带单段 video_location
            loc = dataset.video_location(cam, ep_index, require_exists=False)
            locs = [loc] if loc is not None else []
        if not locs:
            problems.append({"type": "video_unlocatable", "camera": cam})
            continue

        # 探测按文件去重：双 take 的各段可能落在同一文件里
        totals: dict[Path, int | None] = {}
        segs: list[dict[str, Any]] = []
        for path, from_ts, to_ts in locs:
            if not path.is_file():
                missing.append({"camera": cam, "path": str(path)})
                continue
            if path not in totals:
                totals[path] = _probe_video_frames(path, precise=precise)
            total = totals[path]
            if total is None:
                problems.append({"type": "video_unprobeable", "camera": cam, "path": str(path)})
                continue
            # 脏元数据可能给出 NaN/Inf 时间戳：先判有限性，避免 int(round(inf)) 抛
            # OverflowError；这类窗口无法用于帧对齐，退化为按整段视频比对总帧数。
            segs.append({
                "path": path, "total": total,
                "window_valid": (
                    math.isfinite(from_ts) and math.isfinite(to_ts)
                    and from_ts >= 0 and to_ts > from_ts
                ),
                "from_ts": from_ts, "to_ts": to_ts,
            })
        if not segs:
            continue

        if all(s["window_valid"] for s in segs):
            # 按 take 量计量：Σ 各段窗口帧数 vs 全集行数。单段 locs 长度 1，
            # 行为与旧口径一致。
            seg_total = 0
            truncated = False
            for s in segs:
                start = int(round(s["from_ts"] * dataset.fps))
                end = int(round(s["to_ts"] * dataset.fps))
                seg_total += end - start
                if end > s["total"] + tol:
                    problems.append({"type": "video_truncated", "camera": cam,
                                     "expected_end_frame": end,
                                     "actual_total_frames": s["total"]})
                    truncated = True
            if not truncated and abs(seg_total - res.frame_count) > tol:
                problems.append({"type": "count_mismatch", "camera": cam,
                                 "video_frames": seg_total, "rows": res.frame_count,
                                 "diff": seg_total - res.frame_count,
                                 "segments": len(segs)})
        else:
            file_total = sum({s["path"]: s["total"] for s in segs}.values())
            if abs(file_total - res.frame_count) > tol:
                problems.append({"type": "count_mismatch", "camera": cam,
                                 "video_frames": file_total, "rows": res.frame_count,
                                 "diff": file_total - res.frame_count})

    if missing:
        # 文件整缺 = 模态丢失，和「帧数差几帧」是两件事，必须单独成规则，
        # 否则报告会写「视频帧数与 state 行数不一致」，把人引去查帧率和编码。
        res.add(
            "video_missing",
            cameras=[m["camera"] for m in missing],
            missing_count=len(missing),
            expected_cameras=len(cameras),
            sample_paths=[m["path"] for m in missing[:3]],
            note="声明的视频文件在磁盘上不存在（或该相机目录为空）",
        )

    if problems:
        # 全是 unlocatable 说明 meta 给不出路径（编号/模板问题），属不可评估而非数据异常，
        # 降为 info：既不误删数据，又保留在报告里可追溯。
        only_unlocatable = all(p["type"] == "video_unlocatable" for p in problems)
        res.add(
            "frame_mismatch",
            severity="info" if only_unlocatable else None,
            rows=res.frame_count,
            tolerance=tol,
            problems=problems,
        )


def check_task(
    res: EpisodeResult,
    ep_index: int,
    dataset: LeRobotDatasetView,
    *,
    task: str | None = None,
    has_task_index: bool | None = None,
) -> None:
    """任务描述缺失检查。

    ``task`` / ``has_task_index`` 允许调用方直接传入当前 episode 的解析结果：
    流式质检不驻留整张逐帧表，``dataset.frames`` 是空的，不能再靠它查
    ``task_index``（否则流式/precheck 会把所有集误判成 missing_task）。
    """
    if not dataset.locator_available:
        return  # 同上：任务信息定位不到 ≠ 任务缺失
    if task is None:
        task = dataset.task_of(ep_index)
    if task:
        return
    if has_task_index is None:
        has_task_index = "task_index" in dataset.frames.columns
    if not has_task_index and not dataset.tasks:
        res.add("missing_task", reason="不存在任务描述字段（task_index / tasks）")
    elif not dataset.tasks:
        res.add("missing_task", reason="meta/tasks 为空或缺失，task_index 无法解析")
    else:
        res.add("missing_task", reason="任务描述为空字符串")