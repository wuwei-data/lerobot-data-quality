# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""用 MuJoCo 独立复核 G1 限位表、并把 MotionDecode 轨迹按 URDF 运动学回放一遍。

三件事：
  1. 限位：把 URDF 转成 MJCF 编译后，逐关节比对 MuJoCo 看到的 range 与
     config/g1_29dof_limits.json（Tier 2 规则的数据基础），列出不一致项。
  2. 超限：把 W 帧 × D 通道的轨迹逐通道对照限位，统计超限帧数与最大超出量；
     只有一侧超限且方向统一时提示可能是符号翻转（joint_limit 低召回的候选根因）。
  3. 回放：每帧按 root_pos/root_rot + 29 个关节角设置 qpos，用 URDF 运动学
     算左右踝位置，输出脚底高度、穿透深度、接触占比、接触期滑移速度、腾空占比。

关于精度边界（写进输出，避免误读）：
  - URDF 只带几何引用、不带 STL，本工具只建运动学树 + 一个自由基座，不加碰撞体；
    脚底高度 = 踝关节原点 z − --sole-offset（默认 0.035 m，G1 踝到脚底的经验值）。
    因此这里给的是几何量，不是 MuJoCo 接触求解结果。
  - 世界原点是否在地面由数据决定：输出同时给绝对口径（z=0）与本轨迹口径
    （减去脚底高度的 1% 分位），后者用于跨录制场地比较。

用法：
  python tools/mujoco_check_urdf.py --check-limits
  python tools/mujoco_check_urdf.py --motion "data/.../CGC_Forward_Walking_00010.csv"
  python tools/mujoco_check_urdf.py --motion <csv> --json out.json --print-frames 5
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:   # 直接以脚本方式运行时也能 import verticals.*
    sys.path.insert(0, str(REPO))

from verticals.gait_unit.physics import (  # noqa: F401  （保留工具的历史导入口径）
    DEFAULT_LIMITS,
    DEFAULT_SOLE_OFFSET,
    DEFAULT_URDF,
    FEET,
    _clip_metrics,
    _quantile,
    _summarize,
    channel_names,
    check_channels,
    check_limits,
    compile_model,
    joint_names_from_limits,
    load_limits,
    load_lerobot_container,
    replay,
    rpy_to_quat,
)

from verticals.gait_unit.motion import MotionClip


_WORKER: dict = {}


def _init_worker(urdf: str, sole_offset: float, contact_thresh: float) -> None:
    model, qpos_addr, _, feet, _ = compile_model(Path(urdf))
    _WORKER.update({"model": model, "qpos_addr": qpos_addr, "feet": feet,
                    "sole_offset": sole_offset, "contact_thresh": contact_thresh})


def _worker_one(path: str) -> dict:
    from verticals.gait_unit.adapters.motiondecode import load_motiondecode_csv

    try:
        clip = load_motiondecode_csv(path)
        m = _clip_metrics(clip, _WORKER["model"], _WORKER["qpos_addr"], _WORKER["feet"],
                          _WORKER["sole_offset"], _WORKER["contact_thresh"])
        return {"path": path, "ok": True, **m}
    except Exception as exc:                      # 单条坏文件不拖垮整轮扫描
        return {"path": path, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def sweep(root: Path, urdf: Path, sole_offset: float, contact_thresh: float,
          workers: int) -> dict:
    """扫一个目录下所有 MotionDecode CSV，按顶层类别汇总。"""
    files = sorted(str(p) for p in root.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"{root} 下没有 CSV")
    print(f"待回放 {len(files)} 条轨迹，{workers} 个进程", flush=True)

    rows: list[dict] = []
    with cf.ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                initargs=(str(urdf), sole_offset, contact_thresh)) as pool:
        for i, res in enumerate(pool.map(_worker_one, files), 1):
            res["category"] = Path(res["path"]).relative_to(root).parts[0]
            rows.append(res)
            if i % 25 == 0 or i == len(files):
                print(f"  {i}/{len(files)}", flush=True)

    ok = [r for r in rows if r["ok"]]
    bad = [r for r in rows if not r["ok"]]
    groups: dict[str, list[dict]] = {}
    for r in ok:
        groups.setdefault(r["category"], []).append(r)

    return {
        "root": str(root),
        "n_files": len(files),
        "n_ok": len(ok),
        "n_failed": len(bad),
        "failures": [{"path": r["path"], "error": r["error"]} for r in bad],
        "overall": _summarize(ok),
        "categories": {k: _summarize(v) for k, v in sorted(groups.items())},
        "clips": ok,
    }


def check_lerobot(root: Path, urdf: Path, limits_path: Path, sole_offset: float,
                  contact_thresh: float) -> dict:
    """逐 episode 回放一个 LeRobot 容器（episode 之间不拼，避免接缝处假跳变）。"""
    model, qpos_addr, _, feet, _ = compile_model(urdf)
    limits = load_limits(limits_path)
    joints = joint_names_from_limits(limits_path)
    names = channel_names(joints)
    rows = []
    for ep, states, fps in load_lerobot_container(root, limits_path):
        clip = MotionClip(fps=fps, channel_names=names, channels=states)
        m = _clip_metrics(clip, model, qpos_addr, feet, sole_offset, contact_thresh)
        ch = check_channels(clip, limits)
        m["frames_over_limit"] = int(sum(r["frames_below"] + r["frames_above"] for r in ch))
        rows.append({"path": f"{root.name}#ep{ep:03d}", "ok": True, "category": f"ep{ep:03d}", **m})
    return {
        "root": str(root), "n_files": len(rows), "n_ok": len(rows), "n_failed": 0,
        "failures": [],
        "overall": _summarize(rows),
        "categories": {r["category"]: _summarize([r]) for r in rows},
        "clips": rows,
    }


def print_sweep_table(res: dict) -> None:
    """按类别打印 markdown 表（穿透单位 mm，滑移 m/s）。"""

    def fmt(v, nd=3, unit=""):
        return "—" if v is None else f"{v:.{nd}f}{unit}"

    def pct(v):
        return "—" if v is None else f"{v:.1%}"

    def mm(v):
        return "—" if v is None else f"{v * 1000:.1f}"

    header = ("| 类别 | 片段 | 帧 | 相对穿透 p50 / max (mm) | 接触占比 p50 | 滑移中位 p50 (m/s) "
              "| 片段滑移 p95 中位 / p95 (m/s) | 单片段滑移最大 (m/s) | 腾空 p50 |")
    print()
    print(header)
    print("|---|---:|---:|---|---:|---:|---|---:|---:|")

    def line(name: str, s: dict) -> str:
        return (f"| {name} | {s['clips']} | {s['frames']} "
                f"| {mm(s['pen_rel_p50'])} / {mm(s['pen_rel_max'])} "
                f"| {pct(s['contact_p50'])} "
                f"| {fmt(s['slip_p50'])} "
                f"| {fmt(s['slip_c50'])} / {fmt(s['slip_c95'])} "
                f"| {fmt(s['slip_max'])} "
                f"| {pct(s['flight_p50'])} |")

    for name, s in res["categories"].items():
        print(line(name, s))
    print(line("合计", res["overall"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MuJoCo 复核 G1 限位表并回放 MotionDecode 轨迹")
    ap.add_argument("--urdf", default=str(DEFAULT_URDF))
    ap.add_argument("--limits", default=str(DEFAULT_LIMITS))
    ap.add_argument("--motion", help="MotionDecode 宽表 CSV（120 fps）")
    ap.add_argument("--sweep", help="递归回放一个目录下所有 CSV，按顶层目录分类汇总")
    ap.add_argument("--lerobot", help="回放一个 LeRobot v3 容器（MotionDecode 36 通道），逐 episode 汇总")
    ap.add_argument("--workers", type=int, default=1, help="--sweep 的进程数")
    ap.add_argument("--fps", type=float, default=None, help="覆盖数据里的帧率")
    ap.add_argument("--sole-offset", type=float, default=DEFAULT_SOLE_OFFSET,
                    help="踝关节原点到脚底的距离（米），默认 0.035")
    ap.add_argument("--contact-thresh", type=float, default=0.02,
                    help="离地多少米内算接触，默认 0.02")
    ap.add_argument("--check-limits", action="store_true", help="只做限位表比对")
    ap.add_argument("--print-frames", type=int, default=0, help="打印前 N 帧的脚底高度与滑移")
    ap.add_argument("--json", help="把结果写成 JSON")
    args = ap.parse_args(argv)

    try:
        import mujoco  # noqa: F401
    except ImportError:
        print("需要 mujoco：pip install lerobot-data-quality[mujoco]", file=sys.stderr)
        return 2

    urdf, limits_path = Path(args.urdf), Path(args.limits)
    if not urdf.is_file():
        print(f"URDF 不存在: {urdf}", file=sys.stderr)
        return 2

    if args.lerobot:
        res = check_lerobot(Path(args.lerobot), urdf, limits_path, args.sole_offset,
                            args.contact_thresh)
        print(f"容器：{Path(args.lerobot).name}  {res['n_ok']} 个 episode")
        over = [r for r in res["clips"] if r["frames_over_limit"]]
        print(f"通道越限的 episode：{len(over)}/{res['n_ok']}")
        print_sweep_table(res)
        if args.json:
            Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str),
                                       encoding="utf-8")
            print(f"结果 -> {args.json}")
        return 0

    if args.sweep:
        res = sweep(Path(args.sweep), urdf, args.sole_offset, args.contact_thresh,
                    max(1, args.workers))
        print(f"成功 {res['n_ok']} / 失败 {res['n_failed']}")
        for f in res["failures"][:5]:
            print(f"  [失败] {Path(f['path']).name}: {f['error']}")
        print_sweep_table(res)
        if args.json:
            Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str),
                                       encoding="utf-8")
            print(f"结果 -> {args.json}")
        return 0 if not res["n_failed"] else 1

    model, qpos_addr, joint_range, feet, _ = compile_model(urdf)
    limits = load_limits(limits_path)

    out: dict = {"urdf": str(urdf), "limits": str(limits_path),
                 "n_hinge": len(joint_range), "n_table": len(limits)}
    print(f"模型：{len(joint_range)} 个铰链关节，{len(feet)} 个足端 body；限位表 {len(limits)} 项")

    rows = check_limits(joint_range, limits)
    bad = [r for r in rows if r["status"] != "一致"]
    print(f"限位比对：{len(rows) - len(bad)}/{len(rows)} 一致"
          + ("" if not bad else f"，不一致/缺失 {len(bad)} 项"))
    for r in bad:
        print(f"  [{r['status']}] {r['joint']}  urdf={r['urdf']}  表={r['table']}"
              + (f"  Δ=({r.get('d_lower')}, {r.get('d_upper')})" if "d_lower" in r else ""))
    out["limit_rows"] = rows

    if args.motion:
        from verticals.gait_unit.adapters.motiondecode import load_motiondecode_csv

        clip = load_motiondecode_csv(args.motion, fps=args.fps or 120.0)
        print(f"轨迹：{Path(args.motion).name}  {clip.n_frames} 帧 × {clip.n_channels} 通道 @ {clip.fps:g} fps")

        ch_rows = check_channels(clip, limits)
        hits = [r for r in ch_rows if r["frames_below"] or r["frames_above"]]
        print(f"超限：{len(hits)}/{len(ch_rows)} 个通道出现越限"
              + ("" if not hits else f"（合计 {sum(r['frames_below'] + r['frames_above'] for r in hits)} 帧次）"))
        for r in sorted(hits, key=lambda x: -(x["frames_below"] + x["frames_above"]))[:8]:
            print(f"  {r['channel']:38} 下 {r['frames_below']:4} 上 {r['frames_above']:4} 帧"
                  f"  越 {max(r['over_lower'], r['over_upper']):.3f} rad  {r['note']}")
        out["channel_rows"] = ch_rows

        rep = replay(model, qpos_addr, feet, clip, args.sole_offset, args.contact_thresh)
        out["replay"] = rep
        print(f"回放：脚底最低 {rep['sole_min']['median']:.4f} m（p95 {rep['sole_min']['p95']:.4f}），"
              f"地面参考 {rep['ground_ref_z']:.4f} m")
        print(f"  穿透：绝对 {rep['penetration_abs']:.4f} m / 相对本轨迹地面 {rep['penetration_rel']:.4f} m")
        print("  接触占比：" + "  ".join(f"{k.split('_')[0]} {v:.2%}" for k, v in rep["contact_ratio"].items()))
        print(f"  接触期滑移 m/s：中位 {rep['slip_all'].get('median', float('nan')):.4f}，"
              f"p95 {rep['slip_all'].get('p95', float('nan')):.4f}，"
              f"最大 {rep['slip_all'].get('max', float('nan')):.4f}（{rep['slip_all'].get('n', 0)} 帧对）")
        print(f"  腾空占比 {rep['flight_ratio']:.2%}，腾空段 {len(rep['flight_runs'])} 段"
              + (f"，最长 {max(rep['flight_runs'])} 帧" if rep["flight_runs"] else ""))

        if args.print_frames:
            n = min(args.print_frames, clip.n_frames)
            print("  前 %d 帧：" % n)
            for t in range(n):
                print(f"    t={t:4d} 脚底 {rep['per_frame']['sole_min'][t]:+.4f} m "
                      f"L滑移 {rep['per_frame']['slip']['left_ankle_roll_link'][t]:+.4f} "
                      f"R滑移 {rep['per_frame']['slip']['right_ankle_roll_link'][t]:+.4f}")

    if args.json:
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                                   encoding="utf-8")
        print(f"结果 -> {args.json}")

    if args.check_limits and not args.motion:
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
