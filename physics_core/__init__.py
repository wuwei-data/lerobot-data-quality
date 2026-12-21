"""中立物理核心层：URDF 运动学 + MuJoCo 回放 + 逐集物理指标。

从 ``verticals.gait_unit.physics`` 抽出，供通用质检流水线（``pipeline.validator.physics``）
与步态垂直域（``verticals.gait_unit``）共同依赖，消除 pipeline → verticals 的反向依赖。
本层不依赖任何业务域，仅依赖 numpy 与按需导入的 mujoco。
"""

from __future__ import annotations

from .physics import (
    DEFAULT_CONTACT_THRESH,
    DEFAULT_LIMITS,
    DEFAULT_SOLE_OFFSET,
    DEFAULT_URDF,
    FEET,
    REPO,
    ROOT_POS_CHANNELS,
    ROOT_QUAT_CHANNELS_WXYZ,
    UrdfJoint,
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