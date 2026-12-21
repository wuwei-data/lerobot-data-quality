# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""中立物理核心层：URDF 运动学、MuJoCo 回放、逐帧/逐集物理指标、LeRobot 容器取数。

从 verticals.gait_unit.physics 迁出的中立层，供通用质检流水线
（pipeline.validator.physics）与步态垂直域（verticals.gait_unit）共同依赖，
从而消除 pipeline → verticals 的反向依赖。本层零业务域依赖，只依赖 numpy 与
按需导入的 mujoco；MuJoCo 未安装时本模块本身仍可导入。
"""

from __future__ import annotations

import json
import math
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]   # physics_core/physics.py → 仓库根
DEFAULT_URDF = REPO / "tests" / "assets" / "g1_description" / "g1_29dof.urdf"
DEFAULT_LIMITS = REPO / "config" / "g1_29dof_limits.json"
DEFAULT_SOLE_OFFSET = 0.035
DEFAULT_CONTACT_THRESH = 0.02
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
ROOT_POS_CHANNELS = ("root_pos_x(m)", "root_pos_y(m)", "root_pos_z(m)")
ROOT_QUAT_CHANNELS_WXYZ = ("root_rot_w", "root_rot_x", "root_rot_y", "root_rot_z")


@dataclass
class UrdfJoint:
    name: str
    kind: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float | None
    upper: float | None


@dataclass
class _Clip:
    """内核专用的最小轨迹视图（fps + 通道名 + T×D 数值）。

    replay() 只按属性取用，无需依赖业务域的 MotionClip；保持 physics_core 零业务依赖。
    """

    fps: float
    channel_names: tuple[str, ...]
    channels: np.ndarray

    def __post_init__(self) -> None:
        self.channels = np.asarray(self.channels, dtype=np.float64)

    @property
    def n_frames(self) -> int:
        return int(self.channels.shape[0])


def _floats(text: str | None, n: int, default: tuple[float, ...] | None = None) -> tuple[float, ...]:
    if text is None:
        return default if default is not None else (0.0,) * n
    vals = [float(x) for x in text.split()]
    return tuple(vals[:n]) if len(vals) >= n else tuple(default or (0.0,) * n)


def parse_urdf(path: Path) -> tuple[list[str], list[UrdfJoint]]:
    """读 URDF 的链结构。只取运动学需要的字段，网格/惯性一概忽略。"""
    root = ET.parse(path).getroot()
    links = [link.get("name") for link in root.findall("link")]
    joints: list[UrdfJoint] = []
    for j in root.findall("joint"):
        origin = j.find("origin")
        xyz = _floats(origin.get("xyz") if origin is not None else None, 3)
        rpy = _floats(origin.get("rpy") if origin is not None else None, 3)
        axis_el = j.find("axis")
        axis = _floats(axis_el.get("xyz") if axis_el is not None else None, 3,
                       default=(0.0, 0.0, 1.0))
        limit_el = j.find("limit")
        lower = upper = None
        if limit_el is not None:
            if limit_el.get("lower") is not None:
                lower = float(limit_el.get("lower"))
            if limit_el.get("upper") is not None:
                upper = float(limit_el.get("upper"))
        joints.append(UrdfJoint(
            name=j.get("name"), kind=j.get("type"),
            parent=j.find("parent").get("link"), child=j.find("child").get("link"),
            xyz=xyz, rpy=rpy, axis=axis, lower=lower, upper=upper,
        ))
    return links, joints


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """URDF 的固定轴 XYZ（等价于 Rz·Ry·Rx）转 wxyz 四元数。"""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return w, x, y, z


def build_mjcf(links: list[str], joints: list[UrdfJoint]) -> str:
    """把 URDF 链树写成 MJCF：只有一个自由基座，不带任何几何体。"""
    children: dict[str, list[UrdfJoint]] = {}
    child_links = set()
    for j in joints:
        children.setdefault(j.parent, []).append(j)
        child_links.add(j.child)
    roots = [name for name in links if name not in child_links]
    if len(roots) != 1:
        raise ValueError(f"URDF 根链不唯一: {roots}")

    lines = [
        '<mujoco model="g1_29dof_kinematic">',
        '  <compiler angle="radian" autolimits="false"/>',
        '  <option gravity="0 0 0"/>',
        "  <worldbody>",
    ]

    def emit_children(link: str, pad: str) -> None:
        for j in children.get(link, []):
            qw, qx, qy, qz = rpy_to_quat(*j.rpy)
            px, py, pz = j.xyz
            lines.append(f'{pad}<body name="{j.child}" pos="{px} {py} {pz}" '
                         f'quat="{qw} {qx} {qy} {qz}">')
            lines.append(f'{pad}  <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>')
            if j.kind in ("revolute", "continuous"):
                lo = -math.pi if j.lower is None else j.lower
                hi = math.pi if j.upper is None else j.upper
                ax, ay, az = j.axis
                lines.append(f'{pad}  <joint name="{j.name}" type="hinge" '
                             f'axis="{ax} {ay} {az}" range="{lo} {hi}" limited="true"/>')
            elif j.kind != "fixed":
                raise ValueError(f"未支持的关节类型 {j.kind}: {j.name}")
            emit_children(j.child, pad + "  ")
            lines.append(f"{pad}</body>")

    lines.append(f'    <body name="{roots[0]}">')
    lines.append('      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>')
    lines.append("      <freejoint name=\"root\"/>")
    emit_children(roots[0], "      ")
    lines.append("    </body>")
    lines.append("  </worldbody>")
    lines.append("</mujoco>")
    return "\n".join(lines)


def compile_model(urdf: Path):
    """URDF → MJCF → model，并给出 name→qpos 地址与足端 body id。"""
    import mujoco

    links, joints = parse_urdf(urdf)
    model = mujoco.MjModel.from_xml_string(build_mjcf(links, joints))
    qpos_addr: dict[str, int] = {}
    joint_range: dict[str, tuple[float, float]] = {}
    for i in range(model.njnt):
        if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        qpos_addr[name] = int(model.jnt_qposadr[i])
        joint_range[name] = (float(model.jnt_range[i][0]), float(model.jnt_range[i][1]))
    feet = {name: int(model.body(name).id) for name in FEET}
    return model, qpos_addr, joint_range, feet, joints


def load_limits(path: Path) -> dict[str, tuple[float, float]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, tuple[float, float]] = {}
    for name, v in (raw.get("joints") or {}).items():
        if isinstance(v, dict) and "lower" in v and "upper" in v:
            out[name] = (float(v["lower"]), float(v["upper"]))
    return out


def joint_names_from_limits(path: Path) -> list[str]:
    """限位表的键序即 29 个自由度的通道序，与 MotionDecode 宽表一致。"""
    return list(json.loads(Path(path).read_text(encoding="utf-8")).get("joints") or {})


def channel_names(joint_names: list[str]) -> tuple[str, ...]:
    return (*ROOT_POS_CHANNELS, *ROOT_QUAT_CHANNELS_WXYZ,
            *(f"dof_{name}(rad)" for name in joint_names))


def check_limits(joint_range: dict[str, tuple[float, float]],
                 limits: dict[str, tuple[float, float]]) -> list[dict]:
    """MuJoCo 编译后的 range 与限位表逐项比对（rad）。"""
    rows = []
    for name in sorted(set(joint_range) | set(limits)):
        got = joint_range.get(name)
        want = limits.get(name)
        if got is None:
            rows.append({"joint": name, "status": "URDF 缺", "urdf": None, "table": want})
        elif want is None:
            rows.append({"joint": name, "status": "表缺", "urdf": got, "table": None})
        else:
            d_lo, d_hi = got[0] - want[0], got[1] - want[1]
            status = "一致" if max(abs(d_lo), abs(d_hi)) < 1e-6 else "不一致"
            rows.append({"joint": name, "status": status, "urdf": got, "table": want,
                         "d_lower": round(d_lo, 9), "d_upper": round(d_hi, 9)})
    return rows


def check_channels(clip, limits: dict[str, tuple[float, float]], tol: float = 1e-5) -> list[dict]:
    """轨迹逐通道对照限位：超限帧数、最大超出量、单侧性提示。

    默认容差 1e-5 rad：容器里 observation.state 是 float32，限位值 2.8798
    存成 float32 会变成 2.87980008，无容差时会报出 8.1e-08 rad 的假越限。
    """
    rows = []
    for i, ch in enumerate(clip.channel_names):
        name = ch[len("dof_"):-len("(rad)")] if ch.startswith("dof_") and ch.endswith("(rad)") else None
        if name is None or name not in limits:
            continue
        lo, hi = limits[name]
        vals = clip.channels[:, i]
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            continue
        below = int((finite < lo - tol).sum())
        above = int((finite > hi + tol).sum())
        over_lo = float(max(0.0, lo - finite.min() - tol))
        over_hi = float(max(0.0, finite.max() - hi - tol))
        note = ""
        if below and not above and over_lo > 0.1:
            note = "仅下侧超限，疑符号/零位偏差"
        elif above and not below and over_hi > 0.1:
            note = "仅上侧超限，疑符号/零位偏差"
        rows.append({
            "channel": ch, "lower": lo, "upper": hi,
            "min": round(float(finite.min()), 5), "max": round(float(finite.max()), 5),
            "frames_below": below, "frames_above": above,
            "over_lower": round(over_lo, 5), "over_upper": round(over_hi, 5),
            "frames_total": int(finite.size), "note": note,
        })
    return rows


def replay(model, qpos_addr: dict[str, int], feet: dict[str, int], clip,
           sole_offset: float, contact_thresh: float) -> dict:
    """按帧设置 qpos 做正向运动学，给出脚底高度/穿透/接触/滑移/腾空。"""
    import mujoco

    data = mujoco.MjData(model)
    fps = float(clip.fps)
    dt = 1.0 / fps
    idx = {ch: i for i, ch in enumerate(clip.channel_names)}

    def col(name: str) -> np.ndarray:
        return clip.channels[:, idx[name]] if name in idx else np.full(clip.n_frames, np.nan)

    root_pos = np.stack([col(c) for c in ROOT_POS_CHANNELS], axis=1)
    root_quat = np.stack([col(c) for c in ROOT_QUAT_CHANNELS_WXYZ], axis=1)

    sole = {name: np.full(clip.n_frames, np.nan) for name in feet}
    xy = {name: np.zeros((clip.n_frames, 2)) for name in feet}
    for t in range(clip.n_frames):
        data.qpos[:] = 0.0
        data.qpos[0:3] = root_pos[t]
        data.qpos[3:7] = root_quat[t]
        for i, ch in enumerate(clip.channel_names):
            if ch.startswith("dof_") and ch.endswith("(rad)"):
                addr = qpos_addr.get(ch[len("dof_"):-len("(rad)")])
                if addr is not None:
                    data.qpos[addr] = clip.channels[t, i]
        mujoco.mj_forward(model, data)
        for name, bid in feet.items():
            pos = data.xpos[bid]
            sole[name][t] = float(pos[2]) - sole_offset
            xy[name][t] = pos[:2]

    heights = np.vstack([sole[n] for n in feet])
    min_sole = np.nanmin(heights, axis=0)
    ground_ref = float(np.nanpercentile(min_sole, 1)) if np.isfinite(min_sole).any() else 0.0
    contact = {name: sole[name] <= (contact_thresh + ground_ref) for name in feet}

    slip = {}
    for name in feet:
        d = np.linalg.norm(np.diff(xy[name], axis=0), axis=1) / dt
        c = contact[name]
        stable = np.zeros_like(d, dtype=bool)
        if len(c) >= 3:
            stable[1:] = c[1:-1] & c[:-2] & c[2:]
        slip[name] = np.where(stable, d, np.nan)

    all_slip = np.concatenate([slip[n][np.isfinite(slip[n])] for n in feet]) if feet else np.array([])
    flight = ~(contact[FEET[0]] | contact[FEET[1]])
    runs, cur = [], 0
    for flag in flight:
        if flag:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)

    def stat(a: np.ndarray) -> dict:
        a = a[np.isfinite(a)]
        if a.size == 0:
            return {"n": 0}
        return {"n": int(a.size), "median": round(float(np.median(a)), 4),
                "p95": round(float(np.percentile(a, 95)), 4),
                "max": round(float(np.max(a)), 4)}

    return {
        "frames": int(clip.n_frames),
        "fps": fps,
        "sole_offset": sole_offset,
        "contact_thresh": contact_thresh,
        "ground_ref_z": round(ground_ref, 4),
        "sole_min": stat(min_sole),
        "penetration_abs": round(float(max(0.0, -np.nanmin(min_sole))), 4),
        "penetration_rel": round(float(max(0.0, ground_ref - np.nanmin(min_sole))), 4),
        "contact_ratio": {name: round(float(contact[name].mean()), 4) for name in feet},
        "slip_speed": {name: stat(slip[name]) for name in feet},
        "slip_all": stat(all_slip),
        "flight_ratio": round(float(flight.mean()), 4),
        "flight_runs": runs,
        "per_frame": {
            "sole_min": np.round(min_sole, 4).tolist(),
            "contact": {name: contact[name].tolist() for name in feet},
            "slip": {name: np.round(slip[name], 4).tolist() for name in feet},
        },
    }


def _clip_metrics(clip, model, qpos_addr, feet, sole_offset: float, contact_thresh: float) -> dict:
    """单条轨迹的汇总指标（只留标量，便于汇总与进程间传递）。"""
    rep = replay(model, qpos_addr, feet, clip, sole_offset, contact_thresh)
    return {
        "frames": rep["frames"],
        "penetration_rel": rep["penetration_rel"],
        "penetration_abs": rep["penetration_abs"],
        "ground_ref_z": rep["ground_ref_z"],
        "contact_left": rep["contact_ratio"][FEET[0]],
        "contact_right": rep["contact_ratio"][FEET[1]],
        "slip_p50": rep["slip_all"].get("median"),
        "slip_p95": rep["slip_all"].get("p95"),
        "slip_max": rep["slip_all"].get("max"),
        "flight_ratio": rep["flight_ratio"],
    }


def episode_metrics(
    states: np.ndarray,
    *,
    fps: float,
    model,
    qpos_addr: dict[str, int],
    feet: dict[str, int],
    joint_names: list[str],
    sole_offset: float = DEFAULT_SOLE_OFFSET,
    contact_thresh: float = DEFAULT_CONTACT_THRESH,
    max_depth: float = 0.010,
    warn_depth: float = 0.006,
    slip_speed: float = 0.3,
) -> dict[str, Any]:
    """单 episode 的逐帧物理指标，输入列序必须是 wxyz + limits 关节序。"""
    states = np.asarray(states, dtype=np.float64)
    names = channel_names(joint_names)
    if states.ndim != 2 or states.shape[1] != len(names):
        raise ValueError(f"state 形状 {states.shape} 与 {len(names)} 通道不符")
    clip = _Clip(fps=float(fps), channel_names=names, channels=states)
    rep = replay(model, qpos_addr, feet, clip, sole_offset, contact_thresh)

    pf = rep["per_frame"]
    sole = np.asarray(pf["sole_min"], dtype=np.float64)
    ground_ref = float(rep["ground_ref_z"])
    depth_mm = (ground_ref - sole) * 1000.0
    deep = np.where(depth_mm > max_depth * 1000.0)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 双脚都无有效滑移的帧
        slip = np.nanmax(np.vstack([np.asarray(pf["slip"][n], dtype=np.float64) for n in feet]), axis=0)
    contact = np.vstack([np.asarray(pf["contact"][n]) for n in feet]).any(axis=0)
    hot = np.nan_to_num(slip, nan=0.0) > slip_speed
    best_run = run = 0
    for flag in hot:
        run = run + 1 if flag else 0
        best_run = max(best_run, run)
    imax = int(np.nanargmax(slip)) if np.isfinite(slip).any() else -1
    cr = rep["contact_ratio"]
    norms = np.linalg.norm(states[:, 3:7], axis=1)

    return {
        "frames": int(rep["frames"]),
        "ground_ref_mm": round(ground_ref * 1000.0, 2),
        "contact_ratio": round((cr[FEET[0]] + cr[FEET[1]]) / 2.0, 4),
        "flight_ratio": rep["flight_ratio"],
        "pen_max_mm": round(rep["penetration_rel"] * 1000.0, 2),
        "pen_frames_gt10mm": int(len(deep)),
        "pen_frames_gt6mm": int((depth_mm > warn_depth * 1000.0).sum()),
        "pen_gt10_frame_range": f"{int(deep[0])}-{int(deep[-1])}" if len(deep) else "",
        "slip_p95": rep["slip_all"].get("p95") or 0.0,
        "slip_hot_ratio": round(float(hot.sum()) / max(1, int(contact[1:-1].sum())), 4),
        "slip_longest_run_frames": best_run,
        "slip_max": rep["slip_all"].get("max") or 0.0,
        "slip_max_frame": imax,
        "quat_norm_min": round(float(np.min(norms)), 6),
        "quat_norm_max": round(float(np.max(norms)), 6),
    }


def _quantile(values: list[float], q: float) -> float | None:
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return None
    return round(float(np.percentile(vals, q)), 4)


def _summarize(items: list[dict]) -> dict:
    return {
        "clips": len(items),
        "frames": int(sum(r["frames"] for r in items)),
        "pen_rel_p50": _quantile([r["penetration_rel"] for r in items], 50),
        "pen_rel_max": _quantile([r["penetration_rel"] for r in items], 100),
        "contact_p50": _quantile([(r["contact_left"] + r["contact_right"]) / 2 for r in items], 50),
        "slip_p50": _quantile([r["slip_p50"] for r in items], 50),
        "slip_c50": _quantile([r["slip_p95"] for r in items], 50),
        "slip_c95": _quantile([r["slip_p95"] for r in items], 95),
        "slip_max": _quantile([r["slip_max"] for r in items], 100),
        "flight_p50": _quantile([r["flight_ratio"] for r in items], 50),
    }


def load_lerobot_container(root: Path, limits_path: Path) -> list[tuple[int, object]]:
    """LeRobot v3 容器（MotionDecode 36 通道）→ 每个 episode 一条 MotionClip。"""
    import pandas as pd

    files = sorted((root / "data").glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"{root}/data 下没有 parquet")
    frames = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if "observation.state" not in frames.columns:
        raise ValueError(f"{root.name} 没有 observation.state")
    names = channel_names(joint_names_from_limits(limits_path))
    fps = 120.0
    info = root / "meta" / "info.json"
    if not info.is_file():
        info = root / "info.json"
    if info.is_file():
        fps = float(json.loads(info.read_text(encoding="utf-8")).get("fps") or fps)

    out = []
    for ep, sub in frames.groupby("episode_index", sort=True):
        sub = sub.sort_values("frame_index")
        state = np.stack([np.asarray(x, dtype=np.float64) for x in sub["observation.state"]])
        if state.shape[1] != len(names):
            raise ValueError(f"episode {ep} 通道数 {state.shape[1]} != {len(names)}")
        out.append((int(ep), state, fps))
    return out


def load_lerobot_episode_states(
    root: Path, episode_index: int, limits_path: Path
) -> tuple[np.ndarray, float]:
    """按 episode 取容器状态矩阵，供 viewer 等只读回放使用。"""
    episodes = load_lerobot_container(Path(root), Path(limits_path))
    for ep, states, fps in episodes:
        if int(ep) == int(episode_index):
            return states, fps
    raise ValueError(f"容器 {root} 中没有 episode {episode_index}")
