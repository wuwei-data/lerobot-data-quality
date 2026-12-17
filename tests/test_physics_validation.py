# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""物理规则接入测试：默认关闭、规则触发、自检、熔断、三路径一致。"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from conftest import build_dataset, smooth_episode

pytest.importorskip("mujoco")

from pipeline.config import load_config  # noqa: E402
from pipeline.loader import load_dataset  # noqa: E402
from pipeline.validator import validate_dataset  # noqa: E402
from pipeline.validator.physics import (  # noqa: E402
    apply_systemic_guard,
    check_physics,
    gate,
    write_metrics_csv,
)
from pipeline.validator.types import EpisodeResult, ValidationResult  # noqa: E402
from verticals.gait_unit.physics import (  # noqa: E402
    DEFAULT_LIMITS,
    DEFAULT_URDF,
    channel_names,
    compile_model,
    joint_names_from_limits,
)

RULE = "phys_penetration"
JOINTS = joint_names_from_limits(DEFAULT_LIMITS)
NAMES = channel_names(JOINTS)


def _enabled_config(**kwargs):
    cfg = load_config(robot_type="chingmu_mocap_g1")
    section = cfg["defaults"]["physics"]
    section.update({
        "enabled": True, "profile": "g1_29dof_mocap",
        "robot_types": ["chingmu_mocap_g1"],
    })
    section.update(kwargs)
    return cfg


def _stub_config():
    return SimpleNamespace(info={"robot_type": "chingmu_mocap_g1"}, fps=120.0)


def _states(*, drop: bool = False, order: str = "wxyz") -> np.ndarray:
    """600 帧静止轨迹；末尾 5 帧根高度下降 4 cm（低于 1% 地面分位）。"""
    ch = np.zeros((600, len(NAMES)), dtype=np.float64)
    ch[:, 2] = 0.8
    if order == "wxyz":
        ch[:, 3] = 1.0
    else:
        ch[:, 6] = 1.0
    if drop:
        ch[100:105, 2] = 0.76
    return ch


def _run(states: np.ndarray, cfg, dataset=None) -> tuple[EpisodeResult, dict[str, str]]:
    res = EpisodeResult(episode_index=0, frame_count=len(states))
    skipped: dict[str, str] = {}
    check_physics(states, res, cfg, 120.0, dataset or _stub_config(), skipped)
    return res, skipped


def test_disabled_by_default_has_no_side_effect():
    cfg = load_config(robot_type="chingmu_mocap_g1")
    profile, reason = gate(cfg, _stub_config())
    assert profile is None and reason is None
    res, skipped = _run(_states(drop=True), cfg)
    assert RULE not in res.reasons
    assert "phys_metrics" not in res.details
    assert skipped == {}


def test_root_drop_triggers_penetration_rule():
    model, qaddr, _, feet, _ = compile_model(Path(DEFAULT_URDF))
    assert len(model.qpos0) > 0 and len(qaddr) == 29 and len(feet) == 2
    res, skipped = _run(_states(drop=True), _enabled_config())
    assert RULE in res.reasons, (res.details, skipped)
    detail = res.details[RULE]
    assert detail["deep_frames"] == 5
    assert detail["max_depth_mm"] > 10
    assert res.details["phys_metrics"]["pen_frames_gt10mm"] == 5
    assert skipped == {}


def test_no_drop_does_not_trigger():
    res, _ = _run(_states(), _enabled_config())
    assert RULE not in res.reasons
    assert res.details["phys_metrics"]["pen_max_mm"] < 1


def test_quaternion_order_mismatch_is_skipped():
    """配置成 xyzw 但给 wxyz 数据 → 旋转朝向错，接触占比自检必须拦下。"""
    cfg = _enabled_config(root_quat_order="xyzw")
    res, skipped = _run(_states(drop=True), cfg)
    assert RULE not in res.reasons
    assert RULE in skipped
    assert "自检未过" in skipped[RULE]
    assert "skipped_reason" in res.details["phys_metrics"]


def test_state_dim_mismatch_is_skipped():
    cfg = _enabled_config()
    res, skipped = _run(np.zeros((60, 7)), cfg)
    assert RULE not in res.reasons
    assert "维度" in skipped[RULE]


def test_robot_type_gate():
    cfg = _enabled_config()
    profile, reason = gate(cfg, SimpleNamespace(info={"robot_type": "so100_follower"}))
    assert profile is None and "robot_type" in reason


def test_systemic_guard_removes_all_physics_reasons():
    cfg = _enabled_config(max_hit_ratio=0.5)
    results = {}
    for ep in range(6):
        res = EpisodeResult(episode_index=ep, frame_count=600)
        res.details["phys_metrics"] = {"pen_frames_gt10mm": 5, "contact_ratio": 0.9,
                                       "quat_norm_min": 1.0, "quat_norm_max": 1.0}
        if ep < 5:
            res.add(RULE, deep_frames=5)
        results[ep] = res
    validation = ValidationResult(total_episodes=6, results=results, config=cfg,
                                  fps=120.0, dataset_root="x")
    apply_systemic_guard(validation, cfg)
    assert all(RULE not in res.reasons for res in results.values())
    assert any(issue.code == "phys_rule_flood" for issue in validation.dataset_issues)


def test_metrics_csv_written(tmp_path):
    res = EpisodeResult(episode_index=3, frame_count=600)
    res.details["phys_metrics"] = {"pen_max_mm": 1.2, "slip_p95": 0.05}
    validation = ValidationResult(total_episodes=1, results={3: res}, config={},
                                  fps=120.0, dataset_root="x")
    path = write_metrics_csv(validation, tmp_path)
    assert path is not None and path.name == "phys_metrics.csv"
    assert pd.read_csv(path)["episode_index"].tolist() == [3]
    assert write_metrics_csv(ValidationResult(0, {}, {}, 30.0, "x"), tmp_path) is None


def test_three_paths_have_identical_physics_skips(tmp_path):
    """未启用 profile 时，串行/并行/流式都不产生物理告警或指标。"""
    root = build_dataset(tmp_path / "ds", {0: smooth_episode(30, seed=1),
                                          1: smooth_episode(30, seed=2)})
    view = load_dataset(root)
    view.info["robot_type"] = "chingmu_mocap_g1"  # 让 gate 走到 state 维度检查
    cfg = _enabled_config()
    serial = validate_dataset(view, cfg)
    parallel = validate_dataset(view, cfg, workers=2)
    streaming = validate_dataset(view, cfg, streaming=True)
    for result in (serial, parallel, streaming):
        assert all(RULE not in res.reasons for res in result.results.values())
        assert (result.skipped_checks.get(RULE) or "").startswith("state 维度")
        assert not any("phys_metrics" in res.details for res in result.results.values())
