# -*- coding: utf-8 -*-
"""在 LIBERO-3D（非 LeRobot、h5）上按「场景级点云」契约跑点云规则。

第六轮报告里 1,068 条报警全部归因到输入契约被违反。这个脚本按契约重新组织输入：

1. 同一帧内所有 valid 物体点云**拼接成场景级点云**（假设它们同处一个坐标系）；
2. 工作空间边界用**全部帧**估计，不再只用前 200 帧；
3. 时间规则单独统计，并标注「采样点集逐帧变化」这一无法在适配层修复的前提。

用法：
    python -m evaluation.libero3d_pointcloud_probe --demo-dir data/hf_round6
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import h5py
import numpy as np

from pipeline.pointcloud.context import PointCloudContext
from pipeline.pointcloud.rules import apply_temporal_rule, evaluate_frame


def load_scene_frames(path: Path) -> list[np.ndarray]:
    """返回逐帧场景点云（同帧所有 valid 物体拼接后去重）。

    拼接会在物体接触面上产生重复坐标，属适配层的职责，先在这里处理掉，
    否则重复点会被 pc_duplicate 当成采样缺陷。
    """
    frames = []
    with h5py.File(path, "r") as handle:
        for key in sorted(handle.keys()):
            group = handle[key]
            clouds = np.asarray(group["object_pc"][()], dtype=float)
            valid = np.asarray(group["valid"][()], dtype=bool)
            picked = [clouds[i] for i in range(clouds.shape[0]) if valid[i]]
            if not picked:
                continue
            merged = np.concatenate(picked, axis=0)
            _, unique_index = np.unique(np.round(merged, 4), axis=0, return_index=True)
            frames.append(merged[np.sort(unique_index)])
    return frames


def median_nn(points: np.ndarray) -> float:
    """采样点云的中位最近邻距离，用于推导离群判定半径。"""
    if len(points) < 3:
        return 0.0
    dist = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    return float(np.median(dist.min(axis=1)))


def build_ctx(frames: list[np.ndarray], margin_ratio: float = 0.10,
              radius_k: float = 2.5) -> PointCloudContext:
    """按契约：全量估边界、按采样密度推离群半径。

    radius_k 可传入标定工具（``evaluation.pointcloud_outlier_calibration``）反解出的值，
    默认 2.5 与规则默认值保持一致。
    """
    stacked = np.concatenate(frames, axis=0)
    lo = stacked.min(axis=0)
    hi = stacked.max(axis=0)
    margin = margin_ratio * (hi - lo)
    # 半径必须跨帧估计：单帧密度不代表全序列，否则稀疏帧会被判成整帧离群。
    # 用全部帧而不是前 60 帧：demo 内的密度沿时间有系统变化（LIBERO 前段更稠密），
    # 只看开头会把半径估小，标定出的 k 代进来仍然报警。
    sample_nn = [median_nn(frame) for frame in frames]
    sample_nn = [value for value in sample_nn if value > 0]
    radius = (float(np.median(sample_nn)) if sample_nn else 0.0) * radius_k
    return PointCloudContext(
        feature_key="object_pc", dim=3, expected_points=None, config={},
        min_points=16, sparse_ratio=0.02, duplicate_decimals=4,
        max_duplicate_ratio=0.05, outlier_radius=radius, outlier_min_neighbors=2,
        max_outlier_ratio=0.10, max_outside_ratio=0.05,
        workspace_lower=lo - margin, workspace_upper=hi + margin,
        color_scale=1.0, color_max_bad_ratio=0.01,
        temporal_abs_jump=0.05, temporal_mad_k=6.0,
        max_repair_ratio=0.35, jitter_ratio=0.005, resolved={},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LIBERO-3D 点云契约验证")
    parser.add_argument("--demo-dir", default="data/hf_round6")
    parser.add_argument("--margin-ratio", type=float, default=0.10)
    parser.add_argument("--k", type=float, default=2.5,
                        help="离群半径系数；可用 pointcloud_outlier_calibration 反解后代入")
    args = parser.parse_args(argv)

    demos = sorted(Path(args.demo_dir).glob("*.h5"))
    if not demos:
        print(f"{args.demo_dir} 下没有 h5 文件")
        return 1

    total_frames = 0
    per_code_spatial: collections.Counter = collections.Counter()
    per_code_temporal: collections.Counter = collections.Counter()
    for demo in demos:
        frames = load_scene_frames(demo)
        ctx = build_ctx(frames, args.margin_ratio, args.k)
        results = {("demo", i): evaluate_frame(cloud, ("demo", i), ctx)
                   for i, cloud in enumerate(frames)}
        spatial = collections.Counter(r for res in results.values() for r in res.reasons)
        apply_temporal_rule(results, ctx)
        temporal = collections.Counter(
            r for res in results.values() for r in res.reasons if r.startswith("pc_temporal")
        )
        per_code_spatial.update(spatial)
        per_code_temporal.update(temporal)
        total_frames += len(results)
        print(f"{demo.name[:50]:<50} 帧={len(results):<5} 空间规则={dict(spatial) or '无'} "
              f"时间规则={dict(temporal) or '无'}")

    print(f"\n合计 {len(demos)} 个 demo / {total_frames} 帧场景点云")
    print(f"空间规则命中: {dict(per_code_spatial) or '无'}")
    print(f"时间规则命中: {dict(per_code_temporal) or '无'}")
    print("时间规则的前提是「逐帧点集对应」，LIBERO-3D 每帧只重建可见部分，"
          "该前提无法在适配层满足，命中数不作为误报计数。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
