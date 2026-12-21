# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""逐 episode 的物理规则接入：默认关闭、显式启用、软规则、命中熔断。

只复用 verticals.gait_unit.physics 的回放口径，不在质检链路里另算一套。
MuJoCo 模型按进程缓存，子进程在第一次命中时自行编译。
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..config import cfg_get
from physics_core import physics as phys  # 独立中立层：pipeline 不再反向依赖 verticals
from .types import DatasetIssue, EpisodeResult, ValidationResult

LOG = logging.getLogger(__name__)

RULE_CODE = "phys_penetration"


def _resolve_path(value: Any, fallback: Path) -> Path:
    path = Path(str(value)) if value else fallback
    if path.is_absolute() or path.exists():
        return path
    return phys.REPO / path


def gate(config: dict[str, Any], dataset: Any) -> tuple[dict[str, Any] | None, str | None]:
    """返回启用的 profile 与参数；不适用时返回 (None, 原因)。

    关闭状态返回 (None, None)：不写 skipped_checks，保证关闭时报告逐字节不变。
    """
    if not bool(cfg_get(config, "physics.enabled", False)):
        return None, None
    profile = cfg_get(config, "physics.profile")
    if not profile:
        return None, "未配置 physics.profile"

    robot_types = cfg_get(config, "physics.robot_types") or []
    robot_type = str((getattr(dataset, "info", None) or {}).get("robot_type") or "")
    if robot_types and robot_type not in {str(x) for x in robot_types}:
        return None, f"robot_type={robot_type!r} 不在 physics.robot_types 范围"
    state_dim = int(cfg_get(config, "physics.state_dim", 36))
    order = str(cfg_get(config, "physics.root_quat_order", "wxyz")).lower()
    if order not in {"wxyz", "xyzw"}:
        return None, f"不支持的根朝向顺序 {order!r}"

    urdf = _resolve_path(cfg_get(config, "physics.urdf"), phys.DEFAULT_URDF)
    limits = _resolve_path(cfg_get(config, "physics.limits"), phys.DEFAULT_LIMITS)
    if not urdf.is_file() or not limits.is_file():
        return None, f"物理 profile 资源不存在: urdf={urdf}, limits={limits}"
    try:
        import mujoco  # noqa: F401
    except ImportError:
        return None, "未安装 mujoco：pip install lerobot-data-quality[mujoco]"

    return {
        "name": str(profile), "state_dim": state_dim, "order": order,
        "urdf": urdf, "limits": limits,
        "sole_offset": float(cfg_get(config, "physics.sole_offset", phys.DEFAULT_SOLE_OFFSET)),
        "contact_thresh": float(cfg_get(config, "physics.contact_thresh", phys.DEFAULT_CONTACT_THRESH)),
        "max_depth": float(cfg_get(config, "physics.penetration.max_depth", 0.010)),
        "warn_depth": float(cfg_get(config, "physics.penetration.warn_depth", 0.006)),
        "min_frames": int(cfg_get(config, "physics.penetration.min_frames", 3)),
        "slip_speed": float(cfg_get(config, "physics.slip.speed", 0.3)),
        "quat_norm_tol": float(cfg_get(config, "physics.selfcheck.quat_norm_tol", 0.02)),
        "min_contact_ratio": float(cfg_get(config, "physics.selfcheck.min_contact_ratio", 0.0)),
        "max_abs_ground_mm": float(cfg_get(config, "physics.selfcheck.max_abs_ground_mm", 150.0)),
    }, None


@lru_cache(maxsize=8)
def _model(urdf: str, sole_offset: float, contact_thresh: float):
    model, qpos_addr, _, feet, _ = phys.compile_model(Path(urdf))
    return model, qpos_addr, feet


def check_physics(
    arr_s: np.ndarray,
    res: EpisodeResult,
    config: dict[str, Any],
    fps: float,
    dataset: Any,
    skipped: dict[str, str],
) -> None:
    """单集物理规则；不抛异常，不可用时写 skipped 并留空指标。"""
    profile, reason = gate(config, dataset)
    if profile is None:
        if reason:
            skipped.setdefault(RULE_CODE, reason)
        return

    states = np.asarray(arr_s, dtype=np.float64)
    joint_names = phys.joint_names_from_limits(profile["limits"])
    expected = 7 + len(joint_names)
    if states.ndim != 2 or states.shape[1] != expected:
        skipped.setdefault(
            RULE_CODE,
            f"state 维度 {states.shape[1] if states.ndim == 2 else '?'} != {expected}，"
            f"与 profile {profile['name']} 不符",
        )
        return
    if profile["order"] == "xyzw":
        states = np.array(states, copy=True)
        states[:, 3:7] = states[:, [6, 3, 4, 5]]  # xyzw → wxyz

    model, qpos_addr, feet = _model(str(profile["urdf"]), profile["sole_offset"],
                                    profile["contact_thresh"])
    metrics = phys.episode_metrics(
        states, fps=float(fps), model=model, qpos_addr=qpos_addr, feet=feet,
        joint_names=joint_names, sole_offset=profile["sole_offset"],
        contact_thresh=profile["contact_thresh"], max_depth=profile["max_depth"],
        warn_depth=profile["warn_depth"], slip_speed=profile["slip_speed"],
    )
    res.details["phys_metrics"] = metrics

    norm_ok = (metrics["quat_norm_min"] >= 1 - profile["quat_norm_tol"]
               and metrics["quat_norm_max"] <= 1 + profile["quat_norm_tol"])
    # 接触占比只作指标：跳跃/舞蹈片段可能长时间腾空，不能据此拒绝回放。
    # 朝向/布局配错会把地面参考推到 1 m 量级，由下面的范围检查拦截。
    ground_ok = abs(metrics["ground_ref_mm"]) <= profile["max_abs_ground_mm"]
    if not (norm_ok and ground_ok):
        why = ("物理自检未过："
               f"四元数模长 [{metrics['quat_norm_min']}, {metrics['quat_norm_max']}]，"
               f"地面参考 {metrics['ground_ref_mm']:.1f} mm（接触占比仅作指标）")
        metrics["skipped_reason"] = why
        skipped.setdefault(RULE_CODE, why)
        return

    deep = int(metrics["pen_frames_gt10mm"])
    if deep >= profile["min_frames"]:
        res.add(
            RULE_CODE,
            max_depth_mm=metrics["pen_max_mm"],
            deep_frames=deep,
            deep_frame_range=metrics["pen_gt10_frame_range"],
            ground_ref_mm=metrics["ground_ref_mm"],
        )


def apply_systemic_guard(validation: ValidationResult, config: dict[str, Any]) -> None:
    """命中比例过高时整体撤销物理规则，避免阈值误配灌满复核队列。"""
    limit = float(cfg_get(config, "physics.max_hit_ratio", 0.5))
    if not 0 < limit < 1:
        return
    applicable = [
        res for res in validation.results.values()
        if (res.details.get("phys_metrics") or {}).get("skipped_reason") is None
        and "phys_metrics" in res.details
    ]
    if len(applicable) < 5:
        return
    hits = [res for res in applicable if RULE_CODE in res.reasons]
    if len(hits) / len(applicable) <= limit:
        return
    for res in applicable:
        if RULE_CODE in res.reasons:
            res.reasons.remove(RULE_CODE)
        res.details.pop(RULE_CODE, None)
        res.severity_overrides.pop(RULE_CODE, None)
    validation.dataset_issues.append(DatasetIssue(
        code="phys_rule_flood",
        label="物理规则命中比例过高，已整体降级",
        detail={
            "rule": RULE_CODE, "hits": len(hits), "applicable": len(applicable),
            "ratio": round(len(hits) / len(applicable), 3), "limit": limit,
        },
    ))
    LOG.warning("物理规则命中 %d/%d（阈值 %.0f%%），已撤销全部 phys_penetration 告警",
                len(hits), len(applicable), limit * 100)


def write_metrics_csv(validation: ValidationResult, output_dir: Path) -> Path | None:
    """把逐集物理指标写成中间产物；未启用物理规则时不产出文件。"""
    import pandas as pd

    rows = []
    for ep, res in sorted(validation.results.items()):
        m = res.details.get("phys_metrics")
        if not isinstance(m, dict):
            continue
        rows.append({"episode_index": ep, **m})
    if not rows:
        return None
    out = Path(output_dir) / "phys_metrics.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    return out
