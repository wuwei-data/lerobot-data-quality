# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""逐 episode 的检查规则（数值、结构、视频内容）——按规则族拆分的子包。

原单文件 rules.py 已按规则族拆分到本包的子模块，``__init__`` 全量 re-export，
因此 ``from pipeline.validator.rules import check_xxx`` 等既有导入路径与符号保持不变：

- ``_common``：数值矩阵化、帧标签、NaN/Inf 有限性检查
- ``_jump``：action_jump / state_jump 及共享的尖峰核验
- ``_numeric``：空转、关节限位、重复入库、帧数区间、时间戳单调性
- ``_structure``：多模态对齐、meta 一致性、视频帧对齐、任务描述
- ``_video``：黑屏/遮挡检测
"""

from __future__ import annotations

import logging

from ..probes import FFMPEG, FFPROBE, probe_frame_brightness, probe_video_frames
from ._common import (
    LOG,
    _frame_labels,
    _quaternion_dim_mask,
    as_matrix,
    check_finite,
    frame_column,
)
from ._jump import (
    _PULSE_NET_RATIO,
    _SpikeScan,
    _is_pi_wrap,
    _pulse_shaped,
    _scan_spikes,
    check_action_jump,
    check_state_jump,
)
from ._numeric import (
    check_duplicate,
    check_frame_count,
    check_joint_limits,
    check_static,
    check_timestamp,
)
from ._structure import (
    _check_frame_index_gap,
    _check_timestamp_drift,
    _check_video_span,
    _meta_table,
    _video_windows,
    check_alignment,
    check_frame_mismatch,
    check_meta_consistency,
    check_task,
)
from ._video import check_blank_video

__all__ = [
    "as_matrix",
    "check_action_jump",
    "check_alignment",
    "check_blank_video",
    "check_duplicate",
    "check_finite",
    "check_frame_count",
    "check_frame_mismatch",
    "check_joint_limits",
    "check_meta_consistency",
    "check_static",
    "check_state_jump",
    "check_task",
    "check_timestamp",
    "frame_column",
]

_ = (LOG, logging)  # 保留 LOG 可经包访问（logging 仅为显式依赖可见性）