# -*- coding: utf-8 -*-
"""点云离群半径系数 k 标定工具的回归测试。

守三件事：

1. 密度尺度（1-NN 中位）算得对——它错了，推荐的 k 与半径会整体错位；
2. 曲线能区分「同一半径下稠密帧不离群 / 稀疏帧整帧离群」，即 k 确实能按数据反解；
3. 推荐逻辑取「满足 P95 目标的最小 k」，扫描区间不够宽时明确返回 None，不假装有解；
4. 多来源（多个 demo）逐来源标定、整体取最大值——池化会掩盖稀疏来源。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from evaluation.pointcloud_outlier_calibration import (
    FrameSample,
    build_curve,
    build_patch,
    calibrate,
    calibrate_samples,
    choose_k,
    load_frame_samples,
    load_h5_samples,
    main,
    median_nn,
    render,
    render_yaml,
)
from pipeline.pointcloud import PointCloudFormatError

FEATURE = "observation.environment_state"
SIDE = 16
POINTS = SIDE * SIDE   # 256 × 6 超过 loader 的重型特征阈值，自动识别才认得出来
DIM = 6


def _grid_cloud(spacing: float, *, seed: int = 0) -> np.ndarray:
    """边长为 spacing 的均匀点云：1-NN 距离恒等于 spacing，便于精确断言。"""
    xs, ys = np.meshgrid(np.arange(SIDE) * spacing, np.arange(SIDE) * spacing)
    xyz = np.stack([xs.ravel(), ys.ravel(), np.zeros(POINTS)], axis=1)
    colors = np.random.default_rng(seed).uniform(0.2, 0.9, size=(POINTS, 3))
    return np.concatenate([xyz, colors], axis=1).astype(np.float32)


def _write_dataset(root: Path, frames: list[np.ndarray], *, rows_per_group: int = 10) -> Path:
    """写一个只含点云与索引列的最小数据集，行组数可控。"""
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    n = len(frames)
    table = pa.table({
        FEATURE: pa.array([frame.tolist() for frame in frames],
                          type=pa.list_(pa.list_(pa.float32()))),
        "episode_index": pa.array(np.arange(n) // 20, type=pa.int64()),
        "frame_index": pa.array(np.arange(n) % 20, type=pa.int64()),
    })
    pq.write_table(table, root / "data" / "file-000.parquet", row_group_size=rows_per_group)
    info = {
        "codebase_version": "v3.0",
        "robot_type": "calib_robot",
        "fps": 30,
        "total_episodes": 1,
        "total_frames": n,
        "data_path": "data/file-000.parquet",
        "features": {
            FEATURE: {"dtype": "float32", "shape": [POINTS, DIM]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    return root


def _two_scale_cloud(spacing: float, far: float, *, seed: int = 0) -> np.ndarray:
    """一块 spacing 的稠密点 + 一块 far 的稀疏点（两块在 x 上隔开，互不干扰）。"""
    dense = _grid_cloud(spacing, seed=seed)[:, :3].astype(float)
    sparse = _grid_cloud(far, seed=seed + 7)[:, :3].astype(float)
    sparse[:, 0] += 100.0
    return np.concatenate([dense, sparse], axis=0)


def _mixed_samples() -> list[FrameSample]:
    """10 帧稠密（间距 0.05）+ 10 帧稀疏（间距 0.20）：密度中位 = 0.125。"""
    dense = [FrameSample(i, i, _grid_cloud(0.05, seed=i)[:, :3].astype(float))
             for i in range(10)]
    sparse = [FrameSample(100 + i, i, _grid_cloud(0.20, seed=100 + i)[:, :3].astype(float))
              for i in range(10)]
    return dense + sparse


def test_median_nn_matches_grid_spacing():
    assert median_nn(_grid_cloud(0.05)[:, :3]) == pytest.approx(0.05, rel=1e-6)
    assert median_nn(_grid_cloud(0.20)[:, :3]) == pytest.approx(0.20, rel=1e-6)


def test_median_nn_handles_tiny_frames():
    assert median_nn(np.zeros((2, 3))) == 0.0
    assert median_nn(np.zeros((0, 3))) == 0.0


def test_build_curve_distinguishes_dense_and_sparse():
    curve = {row["k"]: row for row in build_curve(
        _mixed_samples(), 0.125, [0.5, 1.0, 2.0],
        min_neighbors=2, max_outlier_ratio=0.10)}

    # k=0.5 → 半径 0.0625：稠密帧有邻居（比例 0），稀疏帧整帧离群（比例 1）
    assert curve[0.5]["median_outlier_ratio"] == pytest.approx(0.5)
    assert curve[0.5]["p95_outlier_ratio"] == 1.0
    assert curve[0.5]["frames_over_threshold"] == 10
    # k=2.0 → 半径 0.25 已覆盖稀疏帧间距 0.20，两类帧都不再离群
    assert curve[2.0]["p95_outlier_ratio"] == 0.0
    assert curve[2.0]["frames_over_threshold"] == 0


def test_choose_k_picks_smallest_qualifying():
    rows = [
        {"k": 3.0, "p95_outlier_ratio": 0.0},
        {"k": 1.0, "p95_outlier_ratio": 0.5},
        {"k": 2.0, "p95_outlier_ratio": 0.005},
    ]
    assert choose_k(rows, 0.01) == 2.0


def test_choose_k_returns_none_when_unreachable():
    assert choose_k([{"k": 2.0, "p95_outlier_ratio": 0.2}], 0.01) is None
    assert choose_k([], 0.01) is None


def test_load_frame_samples_spreads_row_groups(tmp_path: Path):
    root = _write_dataset(tmp_path / "spread", [_grid_cloud(0.05, seed=i) for i in range(40)])
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))

    samples, groups = load_frame_samples(root, info, FEATURE, max_frames=20, max_groups=2)

    assert groups == 2
    assert len(samples) == 20
    # 4 个行组里挑首尾两个，而不是只看开头：应覆盖两段不同的 episode
    assert {sample.episode_index for sample in samples} == {0, 1}


def test_calibrate_end_to_end(tmp_path: Path):
    frames = ([_grid_cloud(0.05, seed=i) for i in range(15)]
              + [_grid_cloud(0.20, seed=100 + i) for i in range(15)])
    root = _write_dataset(tmp_path / "calib", frames, rows_per_group=10)

    payload = calibrate(root, k_min=0.5, k_max=3.0, steps=11, target=0.01, max_frames=30)

    assert payload["feature_key"] == FEATURE
    assert payload["n_frames"] == 30
    assert payload["nn_median_m"] == pytest.approx(0.125, rel=1e-6)
    # 0.5~3.0 步长 0.25：k=1.5 时半径 0.1875 < 0.20 仍整帧离群，k=1.75 才达标
    assert payload["recommended_k"] == pytest.approx(1.75)
    assert payload["default_row"]["k"] == pytest.approx(2.5)
    assert "推荐 k" in render(payload)


def test_load_h5_samples_reuses_scene_contract(tmp_path: Path):
    """非 LeRobot 的 LIBERO-3D 入口：同帧物体拼接 + 去重后才参与标定。"""
    h5py = pytest.importorskip("h5py")
    root = tmp_path / "demos"
    root.mkdir()
    base = _grid_cloud(0.05)[:, :3]
    overlap = base.copy()   # 与 base 完全重叠：拼接后不去重会把点数翻倍
    with h5py.File(root / "demo_0.h5", "w") as handle:
        for i in range(4):
            group = handle.create_group(f"frame_{i}")
            group["object_pc"] = np.stack([base, overlap])
            group["valid"] = np.array([True, True])

    samples, demos = load_h5_samples(root, max_frames=4)

    assert demos == 1
    assert len(samples) == 4
    # 去重后点数 = base 的点数，而不是 2 份拼接的 1.5 倍
    assert all(len(sample.coords) == POINTS for sample in samples)


def test_calibrate_samples_takes_max_k_across_sources():
    """多来源逐来源标定，整体取最大值：稀疏 demo 的结论不能被稠密 demo 摊平。"""
    easy = [FrameSample(i, i, _two_scale_cloud(0.05, 0.10, seed=i), source="easy")
            for i in range(8)]
    hard = [FrameSample(i, i, _two_scale_cloud(0.05, 0.20, seed=20 + i), source="hard")
            for i in range(8)]

    payload = calibrate_samples(
        easy + hard, dataset_path="mem", feature_key="pc", expected_points=None,
        dim=3, n_sources=2, source_unit="demo",
        k_min=0.5, k_max=3.0, steps=11, target=0.01,
    )

    units = {unit["source"]: unit for unit in payload["sources"]}
    # 密度尺度必须逐来源算：(0.05+0.10)/2 = 0.075、(0.05+0.20)/2 = 0.125
    assert units["easy"]["nn_median_m"] == pytest.approx(0.075, rel=1e-3)
    assert units["hard"]["nn_median_m"] == pytest.approx(0.125, rel=1e-3)
    # easy 半径 0.1125 ≥ 0.10 就够（k=1.5）；hard 要 0.21875 ≥ 0.20（k=1.75）
    assert units["easy"]["recommended_k"] == pytest.approx(1.5)
    assert units["hard"]["recommended_k"] == pytest.approx(1.75)
    assert units["hard"]["min_k_no_alarm"] == pytest.approx(1.75)

    # 整体 = 最大值，顶层曲线/密度描述的是决定结论的最差来源
    assert payload["recommended_k"] == pytest.approx(1.75)
    assert payload["curve_source"] == "hard"
    assert payload["curve_n_frames"] == 8
    assert payload["nn_median_m"] == pytest.approx(0.125, rel=1e-3)
    assert payload["n_frames"] == 16
    assert build_patch(payload) == {"pointcloud": {"outlier_radius_k": 1.75}}

    text = render(payload)
    assert "逐来源" in text
    assert "整体推荐 k = 1.75" in text
    patch_text = render_yaml(payload)
    assert "easy" in patch_text and "hard" in patch_text   # 留下逐来源依据


def test_calibrate_samples_single_source_keeps_pooled_behavior():
    """单来源（LeRobot 整个数据集）行为不变：顶层字段就是全量的结论。"""
    payload = calibrate_samples(
        _mixed_samples(), dataset_path="mem", feature_key="pc", expected_points=None,
        dim=3, n_sources=1, source_unit="行组",
        k_min=0.5, k_max=3.0, steps=11, target=0.01,
    )

    assert len(payload["sources"]) == 1
    assert payload["curve_source"] == ""
    assert payload["curve_n_frames"] == payload["n_frames"] == 20
    assert payload["nn_median_m"] == pytest.approx(0.125, rel=1e-6)
    assert payload["recommended_k"] == pytest.approx(1.75)
    assert "逐来源" not in render(payload)


def test_calibrate_samples_unsolvable_source_blocks_overall():
    """任一来源估不出密度或达不到目标，整体就不能给建议（k 是全局配置）。"""
    dense = [FrameSample(i, i, _grid_cloud(0.05, seed=i)[:, :3].astype(float), source="dense")
             for i in range(5)]
    flat = [FrameSample(i, i, np.zeros((8, 3)), source="flat") for i in range(5)]

    payload = calibrate_samples(
        dense + flat, dataset_path="mem", feature_key="pc", expected_points=None,
        dim=3, n_sources=2, source_unit="demo",
        k_min=0.5, k_max=3.0, steps=11, target=0.01,
    )

    assert payload["recommended_k"] is None
    assert build_patch(payload) == {}
    assert "无法给出整体 k" in render(payload)
    assert "没有建议" in render_yaml(payload)


def test_load_h5_samples_splits_by_demo(tmp_path: Path):
    """h5 入口每个 demo 是一个标定单元，帧预算在各 demo 之间均分。"""
    h5py = pytest.importorskip("h5py")
    root = tmp_path / "demos"
    root.mkdir()
    for name, spacing in (("demo_a", 0.05), ("demo_b", 0.20)):
        with h5py.File(root / f"{name}.h5", "w") as handle:
            for i in range(4):
                group = handle.create_group(f"frame_{i}")
                group["object_pc"] = np.stack([_grid_cloud(spacing)[:, :3]])
                group["valid"] = np.array([True])

    samples, demos = load_h5_samples(root, max_frames=4)

    assert demos == 2
    assert len(samples) == 4                     # 均分：每个 demo 2 帧
    assert {sample.source for sample in samples} == {"demo_a", "demo_b"}
    for source, spacing in (("demo_a", 0.05), ("demo_b", 0.20)):
        picked = [sample for sample in samples if sample.source == source]
        assert len(picked) == 2
        assert median_nn(picked[0].coords) == pytest.approx(spacing, rel=1e-6)


def test_render_yaml_emits_reviewable_patch(tmp_path: Path):
    frames = ([_grid_cloud(0.05, seed=i) for i in range(15)]
              + [_grid_cloud(0.20, seed=100 + i) for i in range(15)])
    root = _write_dataset(tmp_path / "yaml", frames, rows_per_group=10)
    payload = calibrate(root, k_min=0.5, k_max=3.0, steps=11, target=0.01, max_frames=30)

    assert build_patch(payload) == {"pointcloud": {"outlier_radius_k": 1.75}}
    text = render_yaml(payload)
    assert "outlier_radius_k: 1.75" in text
    assert "请评审" in text          # 只给建议，不自动生效
    assert "P95 离群比例" in text     # 依据可复核


def test_render_yaml_without_recommendation(tmp_path: Path):
    frames = ([_grid_cloud(0.05, seed=i) for i in range(15)]
              + [_grid_cloud(0.20, seed=100 + i) for i in range(15)])
    root = _write_dataset(tmp_path / "yaml_empty", frames, rows_per_group=10)
    payload = calibrate(root, k_min=0.5, k_max=0.6, steps=2, target=0.001, max_frames=30)

    assert payload["recommended_k"] is None
    assert build_patch(payload) == {}
    text = render_yaml(payload)
    assert "没有建议" in text
    assert "outlier_radius_k" not in text


def test_main_writes_json_and_yaml(tmp_path: Path):
    frames = ([_grid_cloud(0.05, seed=i) for i in range(15)]
              + [_grid_cloud(0.20, seed=100 + i) for i in range(15)])
    root = _write_dataset(tmp_path / "cli", frames, rows_per_group=10)
    json_path = tmp_path / "out.json"
    yaml_path = tmp_path / "patch.yaml"

    code = main([
        "--dataset-path", str(root), "--k-min", "0.5", "--k-max", "3.0", "--steps", "11",
        "--max-frames", "30", "--out", str(json_path), "--yaml", str(yaml_path),
    ])

    assert code == 0
    assert json.loads(json_path.read_text(encoding="utf-8"))["recommended_k"] == pytest.approx(1.75)
    assert "outlier_radius_k: 1.75" in yaml_path.read_text(encoding="utf-8")


def test_main_requires_exactly_one_input():
    assert main(["--dataset-path", "data", "--h5-dir", "data"]) == 2
    assert main([]) == 2


def test_probe_radius_accepts_calibrated_k():
    """标定出的 k 能直接代入第六轮的契约探测脚本重跑。"""
    pytest.importorskip("h5py")   # 探测脚本顶层依赖 h5py
    from evaluation.libero3d_pointcloud_probe import build_ctx

    frames = [_grid_cloud(0.05)[:, :3].astype(float) for _ in range(3)]
    base = build_ctx(frames)
    wider = build_ctx(frames, radius_k=4.0)

    assert base.outlier_radius > 0
    assert wider.outlier_radius == pytest.approx(base.outlier_radius / 2.5 * 4.0)


def test_calibrate_rejects_dataset_without_pointcloud(tmp_path: Path):
    root = tmp_path / "plain"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({
        "features": {"observation.state": {"dtype": "float32", "shape": [7]}}
    }), encoding="utf-8")
    with pytest.raises(PointCloudFormatError):
        calibrate(root)
