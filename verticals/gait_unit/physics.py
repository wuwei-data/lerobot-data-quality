# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""兼容薄封装：物理核心已迁移至中立层 ``physics_core``。

保留原 ``verticals.gait_unit.physics`` 导入路径，re-export 全部符号（含历史工具
使用的私有名 ``_clip_metrics`` / ``_quantile`` / ``_summarize``），使 gait_unit
内部与 tools 的既有导入零改动。新代码请直接依赖 ``physics_core``。

迁移原因：原 physics.py 与 gait_unit 无业务耦合，却是 pipeline → verticals 反向
依赖的唯一入口。抽到中立层后，pipeline 与 verticals 共同依赖 physics_core，
依赖方向单向、可独立部署。
"""

from __future__ import annotations

from physics_core.physics import (
    DEFAULT_CONTACT_THRESH,
    DEFAULT_LIMITS,
    DEFAULT_SOLE_OFFSET,
    DEFAULT_URDF,
    FEET,
    REPO,
    ROOT_POS_CHANNELS,
    ROOT_QUAT_CHANNELS_WXYZ,
    UrdfJoint,
    _clip_metrics,
    _quantile,
    _summarize,
    build_mjcf,
    channel_names,
    check_channels,
    check_limits,
    compile_model,
    episode_metrics,
    joint_names_from_limits,
    load_lerobot_container,
    load_lerobot_episode_states,
    load_limits,
    parse_urdf,
    replay,
    rpy_to_quat,
)

__all__ = [
    "DEFAULT_CONTACT_THRESH",
    "DEFAULT_LIMITS",
    "DEFAULT_SOLE_OFFSET",
    "DEFAULT_URDF",
    "FEET",
    "REPO",
    "ROOT_POS_CHANNELS",
    "ROOT_QUAT_CHANNELS_WXYZ",
    "UrdfJoint",
    "build_mjcf",
    "channel_names",
    "check_channels",
    "check_limits",
    "compile_model",
    "episode_metrics",
    "joint_names_from_limits",
    "load_lerobot_container",
    "load_lerobot_episode_states",
    "load_limits",
    "parse_urdf",
    "replay",
    "rpy_to_quat",
]
