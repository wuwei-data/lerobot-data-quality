# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""生成一个最小 LeRobot v3.0 点云数据集，供基准脚本外部复跑。

    python benchmarks/make_synthetic_pointcloud.py --out /tmp/pc_bench --frames 240
    python benchmarks/bench_pointcloud.py --dataset /tmp/pc_bench --workers 4

点云是加抖动的网格（默认点距 0.02 m），按 ``--defect-ratio`` 轮转注入四类缺陷：

- ``sparse``：抽稀到 1/4 并放大点距 5 倍 → ``pc_outliers``（点数不低于 16，不会先被判 ``pc_empty_or_sparse``）
- ``duplicate``：复制 50% 点 → ``pc_duplicate``
- ``shift``：整帧平移 3 倍跨度 → 只在固定 workspace 配置下报 ``pc_out_of_bounds``；
  基准默认从数据估边界，会把这帧吸进边界内（这是真实行为，不是漏洞）
- ``jump``：质心阶跃 → 只在跑时间规则时报 ``pc_temporal_jump``；
  ``bench_pointcloud.py`` 只跑空间规则，所以看不到

只写 ``data/`` 与 ``meta/info.json``：基准只跑点云规则，不需要视频和任务表。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FEATURE = "observation.environment_state"
DIM = 6          # xyz + 3 个颜色位，够让特征被识别成「重型二维特征」
DEFECTS = ("none", "sparse", "duplicate", "shift", "jump")


def _grid(points: int, spacing: float, rng: np.random.Generator) -> np.ndarray:
    """均匀网格 + 轻微抖动：1-NN 距离≈spacing，密度可被标定工具正确估计。"""
    side = max(2, math.ceil(math.sqrt(points)))
    xs, ys = np.meshgrid(np.arange(side), np.arange(side))
    xyz = np.stack([xs.ravel(), ys.ravel(), np.zeros(side * side)], axis=1)[:points]
    xyz = xyz * spacing + rng.normal(0.0, spacing * 0.05, xyz.shape)
    colors = rng.uniform(0.2, 0.9, size=(points, 3))
    return np.concatenate([xyz, colors], axis=1).astype(np.float32)


def _inject(cloud: np.ndarray, kind: str, spacing: float,
            rng: np.random.Generator) -> np.ndarray:
    """按缺陷类型改一帧，返回新数组（不原地改，便于逐帧对照）。"""
    if kind == "sparse":
        # 抽稀到 1/4 而不是按面积除：点数掉到 min_points 以下会先被判
        # pc_empty_or_sparse，反而测不到离群规则（256 点 ÷ 25 = 10 < 16）
        keep = max(16, len(cloud) // 4)
        return _grid(keep, spacing * 5, rng)
    if kind == "duplicate":
        half = cloud[: len(cloud) // 2]
        return np.concatenate([cloud, half], axis=0)
    if kind == "shift":
        span = len(cloud) ** 0.5 * spacing
        return cloud + np.array([3 * span, 0.0, 0.0, 0, 0, 0], dtype=cloud.dtype)
    if kind == "jump":
        delta = len(cloud) ** 0.5 * spacing
        return cloud + np.array([0.0, delta, 0.0, 0, 0, 0], dtype=cloud.dtype)
    return cloud


def make(out: Path, frames: int, points: int, episodes: int,
         defect_ratio: float, spacing: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)

    defect_kinds = [k for k in DEFECTS if k != "none"]
    rows: list[list[float]] = []
    ep_idx: list[int] = []
    fr_idx: list[int] = []
    frame = 0
    per_ep = max(1, frames // episodes)
    for ep in range(episodes):
        for local in range(per_ep):
            # 缺陷按固定节奏铺开：每 1/ratio 帧换一种，帧间连续便于触发时间规则
            kind = "none"
            if defect_ratio > 0 and local % 2:
                kind = defect_kinds[int(local * defect_ratio) % len(defect_kinds)]
            cloud = _inject(_grid(points, spacing, rng), kind, spacing, rng)
            rows.append(cloud.tolist())
            ep_idx.append(ep)
            fr_idx.append(local)
            frame += 1

    table = pa.table({
        FEATURE: pa.array(rows, type=pa.list_(pa.list_(pa.float32()))),
        "episode_index": pa.array(ep_idx, type=pa.int64()),
        "frame_index": pa.array(fr_idx, type=pa.int64()),
    })
    pq.write_table(table, out / "data" / "chunk-000" / "file-000.parquet",
                   row_group_size=32)
    info = {
        "codebase_version": "v3.0",
        "robot_type": "synthetic_pointcloud",
        "fps": 30,
        "total_episodes": episodes,
        "total_frames": frame,
        "chunks_size": 1,
        "data_path": "data/chunk-000/file-{file_index:03d}.parquet",
        "features": {
            FEATURE: {"dtype": "float32", "shape": [points, DIM],
                      "names": ["x", "y", "z", "r", "g", "b"]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
        },
    }
    (out / "meta" / "info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成最小点云数据集（供基准复跑）")
    parser.add_argument("--out", required=True, help="输出目录（不存在时创建）")
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--points", type=int, default=1024)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--defect-ratio", type=float, default=0.2,
                        help="缺陷帧占比（0 关闭注入，用于量干净基线）")
    parser.add_argument("--spacing", type=float, default=0.02, help="网格点距（米）")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    info = make(Path(args.out), args.frames, args.points, args.episodes,
                args.defect_ratio, args.spacing, args.seed)
    print(f"{args.out}: {info['total_episodes']} 集 / {info['total_frames']} 帧 / "
          f"{args.points} 点/帧 / 缺陷占比 {args.defect_ratio:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
