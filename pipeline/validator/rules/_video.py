# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""视频内容类规则：黑屏/遮挡检测。"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...config import cfg_get
from ...loader import LeRobotDatasetView

from ..types import EpisodeResult


# 视频内容
def check_blank_video(
    res: EpisodeResult, ep_index: int, dataset: LeRobotDatasetView, camera: str | None, config: dict[str, Any]
) -> None:
    """黑屏/遮挡检测：一次 ffmpeg 调用抽多帧缩略图，算灰度标准差。"""
    # 运行时从 rules 包取探针：保持与拆分前相同的可注入语义（测试可 monkeypatch rules.FFMPEG/probe_frame_brightness）
    from . import FFMPEG as _ffmpeg, probe_frame_brightness as _probe_frame_brightness
    if camera is None or not _ffmpeg:
        return
    loc = dataset.video_location(camera, ep_index)
    if loc is None:
        return
    path, from_ts, to_ts = loc
    if not path.is_file():
        return
    if from_ts < 0:
        # meta 给不出该集的视频时间窗（v3 缺列时为 (-1,-1)）：从文件 0 点抽帧
        # 实际判的是同文件里别的 episode 画面，属于不可评估而非数据异常。
        return
    dur = (to_ts - from_ts) if to_ts > from_ts else res.frame_count / max(dataset.fps, 1e-6)
    stats = _probe_frame_brightness(path, max(from_ts, 0.0), max(dur, 0.1))
    if stats is None:
        return
    mean_lum, std_lum = stats
    if not std_lum:
        return
    thr = float(cfg_get(config, "blank_video.lum_std_threshold", 4.0))
    bad_ratio = float(np.mean(np.asarray(std_lum) < thr))
    if bad_ratio < float(cfg_get(config, "blank_video.bad_ratio_threshold", 0.6)):
        return
    res.add(
        "blank_video",
        camera=camera,
        sampled_frames=len(std_lum),
        bad_ratio=round(bad_ratio, 3),
        lum_std_threshold=thr,
        mean_luminance=round(float(np.mean(mean_lum)), 2),
        note="画面近乎纯色/全黑，疑似镜头遮挡或未推流",
    )