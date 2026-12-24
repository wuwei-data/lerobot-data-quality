# -*- coding: utf-8 -*-
"""标定提示的回归测试：报警密度异常时给 k 标定入口的提示，干净数据不打扰。

提示只写日志、不改配置——这里同时守住「不自动改配置」这条约定。
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.pointcloud import validate_pointcloud_dataset

FEATURE = "observation.environment_state"
DIM = 6
POINTS = 1024


def _grid(points: int, spacing: float, *, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    side = max(2, math.ceil(math.sqrt(points)))
    xs, ys = np.meshgrid(np.arange(side) * spacing, np.arange(side) * spacing)
    xyz = np.stack([xs.ravel(), ys.ravel(), np.zeros(side * side)], axis=1)[:points]
    colors = rng.uniform(0.2, 0.9, size=(points, 3))
    return np.concatenate([xyz, colors], axis=1).astype(np.float32)


def _write(root: Path, frames: list[np.ndarray]) -> Path:
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    n = len(frames)
    table = pa.table({
        FEATURE: pa.array([frame.tolist() for frame in frames],
                          type=pa.list_(pa.list_(pa.float32()))),
        "episode_index": pa.array(np.zeros(n, dtype=int), type=pa.int64()),
        "frame_index": pa.array(np.arange(n), type=pa.int64()),
    })
    pq.write_table(table, root / "data" / "chunk-000" / "file-000.parquet")
    info = {
        "codebase_version": "v3.0",
        "robot_type": "advice_robot",
        "fps": 30,
        "total_episodes": 1,
        "total_frames": n,
        "chunks_size": 1,
        "data_path": "data/chunk-000/file-{file_index:03d}.parquet",
        "features": {
            FEATURE: {"dtype": "float32", "shape": [POINTS, DIM]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
        },
    }
    (root / "meta" / "info.json").write_text(
        json.dumps(info, ensure_ascii=False), encoding="utf-8")
    return root


def test_advises_calibration_when_outlier_density_high(tmp_path: Path, caplog):
    # 30 帧正常（点距 0.02）+ 10 帧稀疏（点距 0.5）：密度中位 0.02 → 半径 0.05，
    # 稀疏帧整帧离群 = 25% > 10%
    frames = ([_grid(POINTS, 0.02, seed=i) for i in range(30)]
              + [_grid(64, 0.5, seed=100 + i) for i in range(10)])
    root = _write(tmp_path / "dense_alarm", frames)

    with caplog.at_level(logging.WARNING, logger="pipeline.pointcloud"):
        validate_pointcloud_dataset(root, workers=1)

    messages = [record.message for record in caplog.records]
    assert any("pc_outliers 命中" in message for message in messages)
    assert any("pointcloud_outlier_calibration" in message for message in messages)


def test_clean_dataset_has_no_advice(tmp_path: Path, caplog):
    frames = [_grid(POINTS, 0.02, seed=i) for i in range(40)]
    root = _write(tmp_path / "clean", frames)

    with caplog.at_level(logging.WARNING, logger="pipeline.pointcloud"):
        validate_pointcloud_dataset(root, workers=1)

    assert not any("pointcloud_outlier_calibration" in record.message
                   for record in caplog.records)
