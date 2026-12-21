#!/usr/bin/env python
"""用项目自己的 MuJoCo 适配回放 LeRobot 片段（桌面交互窗口）。

复用 verticals.gait_unit.physics 的 URDF→MJCF 运动学、qpos 映射与物理指标，
只在可视化层给 MJCF 加纯几何显示体（不改碰撞/动力学、不改核心指标口径）。

用法：
  .venv/Scripts/python.exe verticals/gait_unit/replay_viewer.py \
      --root data/chingmu_subset --episode 1

  # 慢放 0.25x，看接触/滑移瞬间
  .venv/Scripts/python.exe verticals/gait_unit/replay_viewer.py \
      --root data/chingmu_subset --episode 11 --rate 0.25

窗口：左键转视角 · 右键平移 · 滚轮缩放 · Ctrl+Q 退出。
默认循环播放；--once 播完停在最后一帧。
"""

from __future__ import annotations

import argparse
import ctypes
import math
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from verticals.gait_unit import physics as phys  # noqa: E402
from verticals.gait_unit.motion import MotionClip  # noqa: E402


def _rgba(name: str) -> str:
    low = name.lower()
    if low.startswith("left"):
        return "0.25 0.65 1 1"
    if low.startswith("right"):
        return "1 0.55 0.2 1"
    if "head" in low:
        return "0.4 0.95 0.55 1"
    if "foot" in low or "ankle" in low:
        return "0.95 0.9 0.35 1"
    return "0.82 0.84 0.88 1"


def _radius(name: str) -> float:
    low = name.lower()
    if "foot" in low or "ankle" in low:
        return 0.045
    if "hand" in low or "wrist" in low:
        return 0.035
    if "head" in low:
        return 0.055
    return 0.028


def build_visual_mjcf(links: list[str], joints: list[phys.UrdfJoint], ground_z: float) -> str:
    """在核心适配的运动学树上加显示几何；关节/坐标系与 core 完全一致。"""
    children: dict[str, list[phys.UrdfJoint]] = {}
    child_links: set[str] = set()
    for j in joints:
        children.setdefault(j.parent, []).append(j)
        child_links.add(j.child)
    roots = [name for name in links if name not in child_links]
    if len(roots) != 1:
        raise ValueError(f"URDF 根链不唯一: {roots}")

    lines = [
        '<mujoco model="lerobot_physics_replay">',
        '  <visual><global offwidth="1000" offheight="700"/></visual>',
        '  <compiler angle="radian" autolimits="false"/>',
        '  <option gravity="0 0 0" timestep="0.001"/>',
        '  <worldbody>',
        f'    <light pos="2 -3 5" directional="true" castshadow="true"/>',
        f'    <geom name="ground_ref" type="plane" pos="0 0 {ground_z:.6f}" '
        f'size="6 6 0.1" rgba="0.18 0.24 0.30 1" contype="0" conaffinity="0"/>',
    ]

    def emit_children(link: str, pad: str) -> None:
        for j in children.get(link, []):
            qw, qx, qy, qz = phys.rpy_to_quat(*j.rpy)
            px, py, pz = j.xyz
            rgba = _rgba(j.child)
            if math.hypot(px, py, pz) > 1e-6:
                lines.append(
                    f'{pad}<geom type="capsule" fromto="0 0 0 {px} {py} {pz}" '
                    f'size="0.016" rgba="{rgba}" contype="0" conaffinity="0"/>'
                )
            lines.append(
                f'{pad}<body name="{j.child}" pos="{px} {py} {pz}" '
                f'quat="{qw} {qx} {qy} {qz}">'
            )
            lines.append(f'{pad}  <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>')
            lines.append(
                f'{pad}  <geom type="sphere" size="{_radius(j.child):.3f}" '
                f'rgba="{rgba}" contype="0" conaffinity="0"/>'
            )
            if j.kind in ("revolute", "continuous"):
                lo = -math.pi if j.lower is None else j.lower
                hi = math.pi if j.upper is None else j.upper
                ax, ay, az = j.axis
                lines.append(
                    f'{pad}  <joint name="{j.name}" type="hinge" axis="{ax} {ay} {az}" '
                    f'range="{lo} {hi}" limited="true"/>'
                )
            elif j.kind != "fixed":
                raise ValueError(f"未支持的关节类型 {j.kind}: {j.name}")
            emit_children(j.child, pad + "  ")
            lines.append(f"{pad}</body>")

    lines.append(f'    <body name="{roots[0]}">')
    lines.append('      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>')
    lines.append(f'      <geom type="sphere" size="0.075" rgba="{_rgba(roots[0])}" '
                 f'contype="0" conaffinity="0"/>')
    lines.append('      <freejoint name="root"/>')
    emit_children(roots[0], "      ")
    lines.append("    </body>")
    lines.append("  </worldbody>")
    lines.append("</mujoco>")
    return "\n".join(lines)


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO / p


def focus_viewer(title: str = "MuJoCo : lerobot_physics_replay") -> None:
    """Windows 下把刚弹出的 viewer 窗口切到前台，避免被聊天窗盖住。"""
    if sys.platform != "win32":
        return
    try:
        user32 = ctypes.windll.user32
        proto = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        found: list[int] = []

        def visit(hwnd, _):
            length = user32.GetWindowTextLengthW(hwnd)
            if length:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                if buf.value == title:
                    found.append(hwnd)
            return True

        user32.EnumWindows(proto(visit), 0)
        if found:
            user32.ShowWindow(found[0], 9)  # SW_RESTORE
            user32.SetForegroundWindow(found[0])
    except Exception:
        pass


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser(description="项目 MuJoCo 适配：LeRobot 片段桌面回放")
    ap.add_argument("--root", required=True, help="LeRobot 容器目录")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--limits", default=str(phys.DEFAULT_LIMITS))
    ap.add_argument("--urdf", default=str(phys.DEFAULT_URDF))
    ap.add_argument("--sole-offset", type=float, default=phys.DEFAULT_SOLE_OFFSET)
    ap.add_argument("--contact-thresh", type=float, default=phys.DEFAULT_CONTACT_THRESH)
    ap.add_argument("--rate", type=float, default=1.0, help="播放倍速；0.25 为慢放")
    ap.add_argument("--once", action="store_true", help="播完停在最后一帧（默认循环）")
    ap.add_argument("--no-follow", action="store_true", help="镜头不跟随根节点，固定在初始位置")
    args = ap.parse_args()

    if args.rate <= 0:
        ap.error("--rate 必须大于 0")

    root, limits, urdf = resolve(args.root), resolve(args.limits), resolve(args.urdf)
    for label, p in (("容器", root), ("限位表", limits), ("URDF", urdf)):
        if not p.exists():
            print(f"错误: {label}不存在: {p}", file=sys.stderr)
            return 2

    states, fps = phys.load_lerobot_episode_states(root, args.episode, limits)
    joint_names = phys.joint_names_from_limits(limits)
    names = phys.channel_names(joint_names)
    clip = MotionClip(fps=fps, channel_names=names, channels=states)

    # 指标口径完全复用项目核心：编译无几何运动学树 → 逐帧 mj_forward。
    model_k, qaddr_k, _, feet_k, _ = phys.compile_model(urdf)
    rep = phys.replay(model_k, qaddr_k, feet_k, clip, args.sole_offset, args.contact_thresh)
    slip = rep["slip_all"]
    print(f"片段: {root.name}#ep{args.episode:03d}  {rep['frames']} 帧 @ {fps:g} fps")
    print(f"地面参考: {rep['ground_ref_z']:.4f} m  相对穿透: {rep['penetration_rel'] * 1000:.1f} mm")
    print(f"接触占比: " + "  ".join(f"{k.split('_')[0]} {v:.1%}" for k, v in rep["contact_ratio"].items()))
    print(f"滑移 m/s: 中位 {slip.get('median', float('nan')):.4f}  "
          f"p95 {slip.get('p95', float('nan')):.4f}  最大 {slip.get('max', float('nan')):.4f}")
    print(f"腾空占比: {rep['flight_ratio']:.1%}   最长 {max(rep['flight_runs']) if rep['flight_runs'] else 0} 帧")
    print("窗口操作: 左键转 · 右键平移 · 滚轮缩放 · Ctrl+Q 退出", flush=True)

    links, joints = phys.parse_urdf(urdf)
    model = mujoco.MjModel.from_xml_string(build_visual_mjcf(links, joints, rep["ground_ref_z"]))
    data = mujoco.MjData(model)

    qaddr = {}
    for i in range(model.njnt):
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
            qaddr[name] = int(model.jnt_qposadr[i])
    dof_cols = []
    for i, ch in enumerate(names):
        if ch.startswith("dof_") and ch.endswith("(rad)"):
            addr = qaddr.get(ch[4:-5])
            if addr is not None:
                dof_cols.append((i, addr))

    root0 = states[0, 0:3]
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [root0[0], root0[1], root0[2]]
        viewer.cam.distance = 3.6
        viewer.cam.azimuth = 35
        viewer.cam.elevation = -15
        focus_viewer()

        dt = 1.0 / float(fps) / args.rate
        t = 0
        last_report = -1
        while viewer.is_running():
            if t >= states.shape[0]:
                if args.once:
                    print("播放结束，保持最后一帧；Ctrl+Q 退出。", flush=True)
                    while viewer.is_running():
                        viewer.sync()
                        time.sleep(0.05)
                    break
                t = 0

            t0 = time.perf_counter()
            row = states[t]
            data.qpos[:] = 0.0
            data.qpos[0:3] = row[0:3]
            data.qpos[3:7] = row[3:7]
            for col, addr in dof_cols:
                data.qpos[addr] = row[col]
            mujoco.mj_forward(model, data)
            if not args.no_follow:
                viewer.cam.lookat[:] = [data.qpos[0], data.qpos[1], data.qpos[2]]
            viewer.sync()

            frame_now = t // 60
            if frame_now != last_report:
                last_report = frame_now
                sole_l = rep["per_frame"]["sole_min"][min(t, rep["frames"] - 1)]
                print(f"  frame {t:5d}/{rep['frames']}  脚底最低 {sole_l:+.4f} m", flush=True)

            t += 1
            wait = dt - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
