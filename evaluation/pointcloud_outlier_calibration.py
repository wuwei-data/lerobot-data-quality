# -*- coding: utf-8 -*-
"""点云离群半径系数 k 的标定工具。

规则 ``pc_outliers`` 的判定半径 = k × 该数据集点云 1-NN 距离的中位数，k 默认 2.5。
这个默认值在稠密机械臂点云上正常，在稀疏大场景上过紧：第六轮 LIBERO-3D 实测
离群比例中位 21.6%、20/20 帧超阈（k=4 时降到 0.86%）。同一套规则不能指望
一个 k 通吃所有采集源。

本工具不修改规则默认值，只回答一个问题：给定数据集，k 取多少合适？
做法是扫一条曲线 k → 半径 → 逐帧离群比例（中位 / P95 / 超阈帧数），
再按「干净数据的离群比例基线」推荐最小可用 k（默认 P95 ≤ 1%）。

标定单元是「一个 demo（h5 源）或整个数据集（LeRobot 源）」，不是一个目录：
把多个 demo 的点云池化后算密度中位，会被点云更稠密的那一方主导（Simpson），
于是一个稀疏 demo 明明在报警，池化后的推荐 k 却看起来够用。多来源时整体推荐
取各来源的最大值——k 是全局配置，只要有一个来源不达标就整体不可用。

为什么按 P95 而不是中位：中位只保证一半帧正常，剩下的一半照样触发报警；
标定的目的是让规则在干净数据上几乎不响，所以取分位数尾部。

用法（仓库根目录）：
    python -m evaluation.pointcloud_outlier_calibration --dataset-path data/gym_xarm_pointcloud
    python -m evaluation.pointcloud_outlier_calibration --dataset-path data/xxx \\
        --k-min 1 --k-max 10 --steps 19 --target 0.01 --out outputs/k_calib.json
    # 非 LeRobot 容器（LIBERO-3D 这类 h5 demo）
    python -m evaluation.pointcloud_outlier_calibration --h5-dir data/hf_round6
    # 产出可评审合并的配置补丁（只写 patch，不自动生效）
    python -m evaluation.pointcloud_outlier_calibration --h5-dir data/hf_round6 \\
        --yaml config/pointcloud_k_libero.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from pipeline.config import cfg_get, load_config
from pipeline.pointcloud import PointCloudFormatError, detect_pointcloud_feature
from pipeline.pointcloud.rules import outlier_ratio
from pipeline.pointcloud.utils import discover_data_files, read_info, rjust, to_matrix, xyz

LOG = logging.getLogger(__name__)


@dataclass
class FrameSample:
    """一帧可用的场景点云（已剔除非有限值，仅保留 xyz）。

    ``source`` 是标定单元的名称：h5 源填 demo 名，LeRobot 源留空（整个数据集一个单元）。
    k 必须按标定单元反解——把多个采集源池化后算密度中位，会被点云更稠密的那一方
    主导（第六轮实测：kitchen 的 0.036 拉高了 LIBERO 的 0.017，推荐 k 反而失效）。
    """
    episode_index: int
    frame_index: int
    coords: np.ndarray
    source: str = ""


def _spread(total: int, budget: int) -> list[int]:
    """在 [0, total) 上均匀取 budget 个下标（尽量覆盖整段，而不是只看开头）。"""
    if total <= 0:
        return []
    if budget >= total:
        return list(range(total))
    return sorted({int(round(i)) for i in np.linspace(0, total - 1, budget)})


def median_nn(coords: np.ndarray, query_limit: int = 512) -> float:
    """点云 1-NN 距离的中位数，即规则推导离群半径用的局部密度尺度。

    点很多时只取 query_limit 个查询点，避免 O(N²) 的方阵撑爆内存；
    查询点集是均匀抽的，与全量分布的差异只影响小数点后几位，不影响 k 的标定。
    """
    pts = np.asarray(coords, dtype=float)
    n = len(pts)
    if n < 3:
        return 0.0
    query = np.unique(np.linspace(0, n - 1, min(n, query_limit)).round().astype(int))
    nearest = np.empty(len(query), dtype=float)
    block = max(1, 2_000_000 // n)   # 每块约 2M 个距离，内存有界
    for start in range(0, len(query), block):
        chunk = pts[query[start:start + block]]
        d2 = ((chunk[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
        rows = np.arange(len(chunk))
        d2[rows, query[start:start + len(chunk)]] = np.inf   # 排除自身
        nearest[start:start + len(chunk)] = np.sqrt(d2.min(axis=1))
    return float(np.median(nearest))


def load_frame_samples(
    root: Path, info: dict[str, Any], feature_key: str, *,
    max_frames: int = 400, max_groups: int = 16,
) -> tuple[list[FrameSample], int]:
    """跨行组均匀抽样读帧，返回 (样本, 实际读到的行组数)。

    不整表读入：先只查 parquet 元数据建立 (文件, 行组, 行数) 清单，再按预算
    均匀挑行组。这样既能覆盖多个 episode/场景，又不会因为数据集有上百万帧
    而把内存吃满。
    """
    files = discover_data_files(root, info)
    inventory: list[tuple[Path, int, int]] = []
    for path in files:
        try:
            pf = pq.ParquetFile(path)
        except Exception as exc:  # noqa: BLE001 - 损坏文件不阻断标定
            LOG.warning("跳过无法打开的 parquet: %s (%s)", path, exc)
            continue
        if feature_key not in set(pf.schema_arrow.names):
            continue
        for rg in range(pf.num_row_groups):
            rows = int(pf.metadata.row_group(rg).num_rows)
            if rows > 0:
                inventory.append((path, rg, rows))
    if not inventory:
        raise PointCloudFormatError(
            f"在 {root} 的 data/*.parquet 中找不到可读的点云列 {feature_key}")

    group_picks = _spread(len(inventory), max(1, int(max_groups)))
    per_group = max(1, int(max_frames) // len(group_picks))
    samples: list[FrameSample] = []
    for pos in group_picks:
        path, rg, _rows = inventory[pos]
        pf = pq.ParquetFile(path)
        names = set(pf.schema_arrow.names)
        columns = [feature_key] + [c for c in ("episode_index", "frame_index") if c in names]
        try:
            data = pf.read_row_group(rg, columns=columns).to_pydict()
        except Exception as exc:  # noqa: BLE001 - 损坏行组不阻断标定
            LOG.warning("跳过损坏的行组 %s#%d: %s", Path(path).name, rg, exc)
            continue
        values = data.get(feature_key) or []
        episodes = data.get("episode_index") or [ -1 ] * len(values)
        frames = data.get("frame_index") or [ -1 ] * len(values)
        for row in _spread(len(values), per_group):
            arr = to_matrix(values[row])
            if arr.size == 0 or arr.shape[1] < 3:
                continue
            finite = arr[np.isfinite(arr).all(axis=1)]
            coords = np.asarray(xyz(finite), dtype=float)
            if len(coords) < 3:
                continue
            samples.append(FrameSample(int(episodes[row]), int(frames[row]), coords))
    return samples, len(group_picks)


def load_h5_samples(demo_dir: Path, max_frames: int = 400) -> tuple[list[FrameSample], int]:
    """读 LIBERO-3D 这类 h5 demo 的场景点云（非 LeRobot 容器的入口）。

    复用第六轮适配器的 ``load_scene_frames``：同帧物体点云拼接后去重，
    否则接触面重复点会被 pc_duplicate 当成采样缺陷。h5py 是可选依赖，
    这里才导入，没装不影响在 LeRobot 数据集上标定。

    每个 demo 是一个标定单元（``FrameSample.source`` = demo 名），帧预算在各 demo
    之间均分：不同 demo 的点云密度可以差一倍，按总帧数比例抽会让长 demo 主导结果。
    返回 (样本, 实际进入采样的 demo 数)。
    """
    from .libero3d_pointcloud_probe import load_scene_frames

    demos = sorted(demo_dir.glob("*.h5"))
    if not demos:
        raise PointCloudFormatError(f"{demo_dir} 下没有 h5 文件")
    per_demo = max(1, int(max_frames) // len(demos))
    samples: list[FrameSample] = []
    for demo in demos:
        clouds: list[np.ndarray] = []
        for cloud in load_scene_frames(demo):
            coords = np.asarray(cloud[:, :3], dtype=float)
            if len(coords) >= 3:
                clouds.append(coords)
        if not clouds:
            LOG.warning("跳过没有可用点云的 demo: %s", demo.name)
            continue
        picked = _spread(len(clouds), min(per_demo, len(clouds)))
        samples.extend(FrameSample(-1, index, clouds[index], source=demo.stem)
                       for index in picked)
    if not samples:
        raise PointCloudFormatError(f"{demo_dir} 的 h5 里没有可用的点云帧")
    return samples, len({sample.source for sample in samples})


def build_curve(
    samples: list[FrameSample], nn_median: float, ks: list[float], *,
    min_neighbors: int, max_outlier_ratio: float,
) -> list[dict[str, Any]]:
    """对每个 k 计算半径与逐帧离群比例分布。"""
    curve: list[dict[str, Any]] = []
    for k in ks:
        radius = max(float(k) * float(nn_median), 1e-9)
        ratios = np.asarray(
            [outlier_ratio(sample.coords, radius, min_neighbors) for sample in samples],
            dtype=float,
        )
        over = int((ratios > max_outlier_ratio).sum())
        curve.append({
            "k": round(float(k), 4),
            "radius_m": round(radius, 6),
            "median_outlier_ratio": round(float(np.median(ratios)), 5),
            "p95_outlier_ratio": round(float(np.percentile(ratios, 95)), 5),
            "max_outlier_ratio": round(float(ratios.max()), 5),
            "frames_over_threshold": over,
            "frames_over_ratio": round(over / len(ratios), 4),
        })
    return curve


def choose_k(rows: list[dict[str, Any]], target: float) -> float | None:
    """返回满足 P95 ≤ target 的最小 k；没有则 None（说明扫描区间不够宽）。"""
    for row in sorted(rows, key=lambda r: r["k"]):
        if row["p95_outlier_ratio"] <= target:
            return float(row["k"])
    return None


def _unit_stats(
    samples: list[FrameSample], *, source: str, ks: list[float], default_k: float,
    neighbors: int, threshold: float, target: float,
) -> dict[str, Any]:
    """单个标定单元（一个 demo / 整个数据集）的密度尺度、曲线与推荐 k。"""
    nn_values = [value for value in (median_nn(sample.coords) for sample in samples)
                 if value > 0]
    if not nn_values:
        return {
            "source": source,
            "n_frames": len(samples),
            "nn_median_m": None,
            "nn_p10_m": None,
            "nn_p90_m": None,
            "curve": [],
            "default_row": None,
            "recommended_k": None,
            "min_k_no_alarm": None,
            "note": "该来源的帧都估不出密度（有效点<3 或点完全重合）",
        }
    nn_median = float(np.median(nn_values))
    curve = build_curve(samples, nn_median, ks, min_neighbors=neighbors,
                        max_outlier_ratio=threshold)
    # 默认值的参考行单独算：用户可能把扫描区间整体挪开，那时「最近的 k」不能冒充默认 k
    default_row = build_curve(samples, nn_median, [default_k], min_neighbors=neighbors,
                              max_outlier_ratio=threshold)[0]
    zero_alarm = [row["k"] for row in sorted(curve, key=lambda r: r["k"])
                  if row["frames_over_threshold"] == 0]
    return {
        "source": source,
        "n_frames": len(samples),
        "nn_median_m": round(nn_median, 6),
        "nn_p10_m": round(float(np.percentile(nn_values, 10)), 6),
        "nn_p90_m": round(float(np.percentile(nn_values, 90)), 6),
        "curve": curve,
        "default_row": default_row,
        "recommended_k": choose_k(curve, target),
        # 与 P95 口径并列的诊断量：第一个一帧都不超阈的 k（比 P95 更严）
        "min_k_no_alarm": zero_alarm[0] if zero_alarm else None,
        "note": "",
    }


def calibrate_samples(
    samples: list[FrameSample],
    *,
    dataset_path: str,
    feature_key: str,
    expected_points: int | None,
    dim: int,
    n_sources: int,
    source_unit: str,
    config: dict[str, Any] | None = None,
    k_min: float = 2.0,
    k_max: float = 8.0,
    steps: int = 13,
    target: float = 0.01,
    min_neighbors: int | None = None,
    max_outlier_ratio: float | None = None,
) -> dict[str, Any]:
    """对已抽好的帧反解 k，返回可直接写 JSON 的标定结果。

    标定单元 = ``FrameSample.source``。逐单元独立算 1-NN 中位与曲线，整体推荐取
    各单元的最大值（任一单元达不到目标，整体就不可用）；池化后再算会掩盖稀疏来源。
    顶层 ``curve`` / ``nn_median_m`` 等字段描述的是最差单元，即决定结论的那一个。
    """
    if not samples:
        raise PointCloudFormatError("采样到的帧全部为空或有效点不足 3 个，无法标定")
    config = config or load_config()
    default_k = float(cfg_get(config, "pointcloud.outlier_radius_k", 2.5))
    neighbors = int(min_neighbors if min_neighbors is not None
                    else cfg_get(config, "pointcloud.outlier_min_neighbors", 2))
    threshold = float(max_outlier_ratio if max_outlier_ratio is not None
                      else cfg_get(config, "pointcloud.max_outlier_ratio", 0.10))

    grouped: dict[str, list[FrameSample]] = {}
    for sample in samples:
        grouped.setdefault(sample.source or "", []).append(sample)
    ks = sorted({round(float(k), 4) for k in np.linspace(k_min, k_max, steps)})
    units = [_unit_stats(group, source=name, ks=ks, default_k=default_k,
                         neighbors=neighbors, threshold=threshold, target=target)
             for name, group in grouped.items()]

    ranked = [unit for unit in units if unit["curve"]]
    if not ranked:
        raise ValueError("采样帧的点云密度不可估（每帧有效点<3 或完全重合），无法标定 k")

    def _worse_key(unit: dict[str, Any]) -> tuple[int, float, float]:
        # 无解的单元排最前（最差），其次比推荐 k，最后比密度中位
        return (1 if unit["recommended_k"] is None else 0,
                float(unit["recommended_k"] or 0.0),
                float(unit["nn_median_m"] or 0.0))

    worst = max(ranked, key=_worse_key)
    recommended = (None if any(unit["recommended_k"] is None for unit in units)
                   else max(float(unit["recommended_k"]) for unit in units))

    return {
        "dataset_path": dataset_path,
        "feature_key": feature_key,
        "expected_points": expected_points,
        "dim": dim,
        "n_frames": len(samples),
        "n_sources": n_sources,
        "source_unit": source_unit,
        "nn_median_m": worst["nn_median_m"],
        "nn_p10_m": worst["nn_p10_m"],
        "nn_p90_m": worst["nn_p90_m"],
        "target_p95": target,
        "max_outlier_ratio": round(threshold, 5),
        "min_neighbors": neighbors,
        "default_k": round(default_k, 4),
        "default_row": worst["default_row"],
        "k_range": [round(float(k_min), 4), round(float(k_max), 4)],
        "curve": worst["curve"],
        "curve_source": worst["source"],
        "curve_n_frames": worst["n_frames"],
        "min_k_no_alarm": worst["min_k_no_alarm"],
        "recommended_k": recommended,
        "sources": units,
    }


def calibrate(
    root: str | Path,
    *,
    feature_key: str | None = None,
    config: dict[str, Any] | None = None,
    k_min: float = 2.0,
    k_max: float = 8.0,
    steps: int = 13,
    target: float = 0.01,
    max_frames: int = 400,
    max_groups: int = 16,
    min_neighbors: int | None = None,
    max_outlier_ratio: float | None = None,
) -> dict[str, Any]:
    """在 LeRobot 数据集上反解 k（自动识别点云特征、跨行组抽样）。"""
    dataset_root = Path(root).expanduser().resolve()
    info = read_info(dataset_root)
    features = info.get("features") or {}
    key = feature_key or detect_pointcloud_feature(features)
    if not key:
        raise PointCloudFormatError(
            "info.json 里没有二维点云特征（需要 shape=[N, D] 且 D≥3 的浮点特征）")
    spec = features.get(key) or {}
    shape = spec.get("shape") or []
    expected_points = int(shape[0]) if len(shape) == 2 else None
    dim = int(shape[1]) if len(shape) == 2 else 0

    samples, groups_used = load_frame_samples(
        dataset_root, info, key, max_frames=max_frames, max_groups=max_groups)
    return calibrate_samples(
        samples,
        dataset_path=str(dataset_root),
        feature_key=key,
        expected_points=expected_points,
        dim=dim,
        n_sources=groups_used,
        source_unit="行组",
        config=config or load_config(robot_type=info.get("robot_type")),
        k_min=k_min,
        k_max=k_max,
        steps=steps,
        target=target,
        min_neighbors=min_neighbors,
        max_outlier_ratio=max_outlier_ratio,
    )


def _source_text(payload: dict[str, Any]) -> str:
    """采样来源的可读描述；英文单位前补空格，中文单位不补。"""
    unit = payload["source_unit"]
    sep = " " if unit.isascii() else ""
    return f"{payload['n_sources']} 个{sep}{unit}"


def _short_name(name: str, width: int = 34) -> str:
    """压到表格列宽；掐中间而不是掐头，场景名与 demo 序号都还能认出来。"""
    if len(name) <= width:
        return name
    head = width // 2 - 1
    return f"{name[:head]}…{name[-(width - head - 1):]}"


def render(payload: dict[str, Any]) -> str:
    """把标定结果渲染成终端表格 + 结论。"""
    points = payload["expected_points"]
    count_text = f"每帧 {points} 点" if points else "每帧点数不固定"
    units = payload.get("sources") or []
    curve_frames = payload.get("curve_n_frames") or payload["n_frames"]
    lines = [
        f"数据集: {payload['dataset_path']}",
        f"点云特征: {payload['feature_key']}（{count_text} × {payload['dim']} 维）",
        (f"采样: {payload['n_frames']} 帧 / {_source_text(payload)}；"
         f"1-NN 中位 {payload['nn_median_m']:.4f} m"
         f"（P10 {payload['nn_p10_m']:.4f} / P90 {payload['nn_p90_m']:.4f}）"),
        (f"判据: P95 离群比例 ≤ {payload['target_p95'] * 100:.2f}%；"
         f"单帧阈值 max_outlier_ratio = {payload['max_outlier_ratio'] * 100:.2f}%，"
         f"min_neighbors = {payload['min_neighbors']}"),
    ]
    if len(units) > 1:
        lines.extend([
            "",
            f"逐来源（标定单元 = 单个{payload['source_unit']}；池化会掩盖稀疏来源）:",
            f"{rjust('来源', 34)}  {rjust('帧数', 5)}  {rjust('1-NN中位', 8)}  "
            f"{rjust('k=2.5超阈', 9)}  {rjust('k=2.5 P95', 9)}  "
            f"{rjust('零超阈k', 7)}  {rjust('推荐k', 6)}",
        ])
        for unit in units:
            shown = _short_name(unit["source"])
            if unit["nn_median_m"] is None:
                lines.append(f"{rjust(shown, 34)}  "
                             f"{rjust(str(unit['n_frames']), 5)}  "
                             f"{rjust('n/a', 8)}  {rjust('-', 9)}  {rjust('-', 9)}  "
                             f"{rjust('-', 7)}  {rjust('无解', 6)}")
                continue
            row = unit["default_row"]
            zero = unit["min_k_no_alarm"]
            rec = unit["recommended_k"]
            nn_text = f"{unit['nn_median_m']:.4f}"
            over_text = f"{row['frames_over_threshold']}/{unit['n_frames']}"
            p95_text = f"{row['p95_outlier_ratio'] * 100:.2f}%"
            zero_text = "-" if zero is None else f"{zero:.2f}"
            rec_text = "无解" if rec is None else f"{rec:.2f}"
            lines.append(
                f"{rjust(shown, 34)}  {rjust(str(unit['n_frames']), 5)}  "
                f"{rjust(nn_text, 8)}  {rjust(over_text, 9)}  {rjust(p95_text, 9)}  "
                f"{rjust(zero_text, 7)}  {rjust(rec_text, 6)}"
            )
        overall = payload["recommended_k"]
        if overall is None:
            lines.append(
                f"整体无解：来源 {_short_name(payload['curve_source'])} 在扫描区间内"
                "达不到 P95 目标，不能用一个 k 覆盖全部来源"
            )
        else:
            lines.append(
                f"整体推荐 k = {overall:.2f}"
                f"（由最差的来源决定：{_short_name(payload['curve_source'])}）"
            )
            recs = {unit["recommended_k"] for unit in units if unit["recommended_k"] is not None}
            if len(recs) > 1:
                lines.append(
                    f"注意: 各来源推荐值在 {min(recs):.2f}~{max(recs):.2f} 之间不一致，"
                    "全局 k 只能取最大（对稠密来源偏松）；更稳的做法是在各适配器上分别配置"
                )

    if payload.get("curve_source"):
        lines.append("")
        lines.append(f"曲线（来源 {_short_name(payload['curve_source'])}，{curve_frames} 帧）:")
    else:
        lines.append("")
    lines.append(
        f"{rjust('k', 6)}  {rjust('半径(m)', 9)}  {rjust('离群中位', 9)}  "
        f"{rjust('P95', 8)}  {rjust('超阈帧', 7)}  {rjust('超阈比例', 8)}"
    )
    for row in payload["curve"]:
        k_text = f"{row['k']:.2f}"
        radius_text = f"{row['radius_m']:.4f}"
        median_text = f"{row['median_outlier_ratio'] * 100:.2f}%"
        p95_text = f"{row['p95_outlier_ratio'] * 100:.2f}%"
        over_text = f"{row['frames_over_threshold']}/{curve_frames}"
        over_ratio = f"{row['frames_over_ratio'] * 100:.1f}%"
        mark = "  ← 默认" if abs(row["k"] - payload["default_k"]) < 1e-9 else ""
        lines.append(
            f"{rjust(k_text, 6)}  {rjust(radius_text, 9)}  {rjust(median_text, 9)}  "
            f"{rjust(p95_text, 8)}  {rjust(over_text, 7)}  {rjust(over_ratio, 8)}{mark}"
        )
    lines.append("")

    default_row = payload["default_row"]
    lines.append(
        f"默认 k={payload['default_k']:.2f}: 半径 {default_row['radius_m']:.4f} m，"
        f"离群中位 {default_row['median_outlier_ratio'] * 100:.2f}%，"
        f"P95 {default_row['p95_outlier_ratio'] * 100:.2f}%，"
        f"超阈 {default_row['frames_over_threshold']}/{curve_frames}"
    )
    if payload.get("min_k_no_alarm") is not None:
        lines.append(
            f"首个零超阈 k = {payload['min_k_no_alarm']:.2f}"
            "（不再有任何帧触发 pc_outliers 的最小 k；与 P95 口径互补，"
            "两者取哪个取决于是否容忍个别帧报警）"
        )
    recommended = payload["recommended_k"]
    target = payload["target_p95"]
    lower, upper = payload["k_range"]
    if recommended is None:
        blocked = next((unit for unit in units if unit["recommended_k"] is None), None)
        name = (blocked or {}).get("source") or payload.get("curve_source") or ""
        if blocked is None or not blocked["curve"]:
            lines.append(f"来源 {name} 的点云密度不可估（有效点<3 或完全重合），无法给出整体 k")
        else:
            last = blocked["curve"][-1]
            lines.append(
                f"来源 {name} 在 [{lower:.2f}, {upper:.2f}] 内没有 k 能让 "
                f"P95 ≤ {target * 100:.2f}%；最大 k={last['k']:.2f} 时 P95 仍为 "
                f"{last['p95_outlier_ratio'] * 100:.2f}%，建议提高 --k-max"
            )
    else:
        chosen = next(row for row in payload["curve"] if row["k"] == recommended)
        lines.append(
            f"推荐 k = {recommended:.2f}（半径 {chosen['radius_m']:.4f} m，"
            f"P95 {chosen['p95_outlier_ratio'] * 100:.2f}%）"
        )
        at_lower = recommended <= lower + 1e-9
        at_upper = recommended >= upper - 1e-9
        if at_lower:
            lines.append("注意: 推荐值落在扫描下界，实际最小可用 k 可能更小；可降低 --k-min 复测")
        if at_upper:
            lines.append("注意: 推荐值落在扫描上界，建议提高 --k-max 确认边界")
        if default_row["p95_outlier_ratio"] > target:
            scope = "在最差来源上" if len(units) > 1 else "在该数据上"
            lines.append(
                f"结论: 默认 k {scope}偏紧，预计 "
                f"{default_row['frames_over_ratio'] * 100:.1f}% 的帧会触发 pc_outliers；"
                f"建议改用 k={recommended:.2f}"
            )
        elif abs(default_row["k"] - recommended) < 1e-9:
            lines.append("结论: 默认 k 与推荐值一致，无需调整")
        elif at_lower:
            lines.append(
                "结论: 默认 k 满足 P95 目标但比达标最小 k 更宽松，真实离群点可能被放过；"
                "可用更小的 k（下界待复测）"
            )
        else:
            lines.append(
                f"结论: 默认 k 满足 P95 目标但比达标最小 k 更宽松，真实离群点可能被放过；"
                f"可收紧到 k={recommended:.2f}"
            )
    return "\n".join(lines)


def build_patch(payload: dict[str, Any]) -> dict[str, Any]:
    """给出可合并进 config/default.yaml 的建议（空 dict 表示没有建议）。"""
    recommended = payload["recommended_k"]
    if recommended is None:
        return {}
    return {"pointcloud": {"outlier_radius_k": round(float(recommended), 2)}}


def render_yaml(payload: dict[str, Any]) -> str:
    """渲染成带依据注释的 YAML 片段。

    只产出 patch、不写死到配置里：阈值随采集源变化，是否采纳要人看过曲线再定，
    这与 pipeline.tuning 的约定一致（建议归建议，生效归评审）。
    """
    lines = ["# 由 evaluation.pointcloud_outlier_calibration 生成；"
             "请评审后再合并进 config/default.yaml"]
    curve_frames = payload.get("curve_n_frames") or payload["n_frames"]
    patch = build_patch(payload)
    if not patch:
        blocked = next((unit for unit in payload.get("sources") or []
                        if unit["recommended_k"] is None and unit["curve"]), None)
        if blocked is not None:
            last = blocked["curve"][-1]
            lines.append(
                f"# 没有建议：来源 {blocked['source']} 在 "
                f"k∈[{payload['k_range'][0]:.2f}, {payload['k_range'][1]:.2f}] 内 "
                f"P95 最低仍是 {last['p95_outlier_ratio'] * 100:.2f}%，"
                f"高于目标 {payload['target_p95'] * 100:.2f}%；应先放宽 --k-max"
            )
            return "\n".join(lines) + "\n"
        worst = payload["curve"][-1]
        lines.append(
            f"# 没有建议：k∈[{payload['k_range'][0]:.2f}, {payload['k_range'][1]:.2f}] 内 "
            f"P95 最低仍是 {worst['p95_outlier_ratio'] * 100:.2f}%，"
            f"高于目标 {payload['target_p95'] * 100:.2f}%；应先放宽 --k-max"
        )
        return "\n".join(lines) + "\n"

    chosen = next(row for row in payload["curve"] if row["k"] == payload["recommended_k"])
    default_row = payload["default_row"]
    lines.extend([
        f"# 数据集: {payload['dataset_path']}（特征 {payload['feature_key']}）",
        (f"# 依据: {payload['n_frames']} 帧 / {_source_text(payload)}，"
         f"1-NN 中位 {payload['nn_median_m']:.4f} m"
         + (f"（取自最差来源 {payload['curve_source']}，{curve_frames} 帧）"
            if payload.get("curve_source") else "")),
        (f"# 预期: P95 离群比例 {chosen['p95_outlier_ratio'] * 100:.2f}%"
         f"（目标 ≤ {payload['target_p95'] * 100:.2f}%），"
         f"超阈帧 {chosen['frames_over_threshold']}/{curve_frames}"),
        (f"# 对照: 默认 k={payload['default_k']:.2f} 时 P95 "
         f"{default_row['p95_outlier_ratio'] * 100:.2f}%，"
         f"超阈 {default_row['frames_over_threshold']}/{curve_frames}"),
    ])
    units = payload.get("sources") or []
    if len(units) > 1:
        lines.append("# 逐来源（整体 k 取值最大的来源，保证每个来源都达标）:")
        for unit in units:
            if unit["nn_median_m"] is None:
                lines.append(f"#   {unit['source']}: {unit['n_frames']} 帧，密度不可估")
                continue
            row = unit["default_row"]
            rec = unit["recommended_k"]
            rec_text = "无解" if rec is None else f"{rec:.2f}"
            lines.append(
                f"#   {unit['source']}: {unit['n_frames']} 帧，"
                f"1-NN 中位 {unit['nn_median_m']:.4f} m，"
                f"k=2.5 超阈 {row['frames_over_threshold']}/{unit['n_frames']}"
                f"（P95 {row['p95_outlier_ratio'] * 100:.2f}%），"
                f"推荐 k={rec_text}"
            )
    lines.extend([
        "pointcloud:",
        f"  outlier_radius_k: {patch['pointcloud']['outlier_radius_k']:.2f}",
    ])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="点云离群半径系数 k 标定")
    parser.add_argument("--dataset-path", default=None, help="LeRobot 数据集根目录（含 meta/info.json）")
    parser.add_argument("--h5-dir", default=None,
                        help="非 LeRobot 的 LIBERO-3D 类 h5 demo 目录（与 --dataset-path 二选一）")
    parser.add_argument("--feature", default=None, help="点云特征名；默认从 info.json 自动识别")
    parser.add_argument("--config", default=None, help="可选配置文件（沿用 pointcloud.* 默认值）")
    parser.add_argument("--k-min", type=float, default=2.0)
    parser.add_argument("--k-max", type=float, default=8.0)
    parser.add_argument("--steps", type=int, default=13)
    parser.add_argument("--target", type=float, default=0.01, help="P95 离群比例目标，默认 1%%")
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--max-groups", type=int, default=16)
    parser.add_argument("--min-neighbors", type=int, default=None)
    parser.add_argument("--max-outlier-ratio", type=float, default=None)
    parser.add_argument("--out", default=None, help="标定结果 JSON 输出路径")
    parser.add_argument("--yaml", default=None, help="建议补丁 YAML 输出路径（需人工评审后合并）")
    args = parser.parse_args(argv)

    if args.k_min <= 0 or args.k_max <= args.k_min or args.steps < 1:
        print("参数错误：需要 0 < k-min < k-max 且 steps ≥ 1")
        return 2
    if not 0 < args.target < 1:
        print("参数错误：--target 需要在 (0, 1) 之间（它是比例，不是百分数）")
        return 2
    if bool(args.dataset_path) == bool(args.h5_dir):
        print("参数错误：--dataset-path 与 --h5-dir 必须且只能给一个")
        return 2

    config = load_config(path=args.config) if args.config else None
    try:
        if args.h5_dir:
            h5_root = Path(args.h5_dir)
            if not h5_root.is_dir():
                print(f"demo 目录不存在: {h5_root}")
                return 1
            samples, demos = load_h5_samples(h5_root, args.max_frames)
            payload = calibrate_samples(
                samples,
                dataset_path=str(h5_root.resolve()),
                feature_key="场景点云（同帧物体拼接去重）",
                expected_points=None,
                dim=3,
                n_sources=demos,
                source_unit="demo",
                config=config,
                k_min=args.k_min,
                k_max=args.k_max,
                steps=args.steps,
                target=args.target,
                min_neighbors=args.min_neighbors,
                max_outlier_ratio=args.max_outlier_ratio,
            )
        else:
            root = Path(args.dataset_path)
            if not root.is_dir():
                print(f"数据集目录不存在: {root}")
                return 1
            payload = calibrate(
                root,
                feature_key=args.feature,
                config=config,
                k_min=args.k_min,
                k_max=args.k_max,
                steps=args.steps,
                target=args.target,
                max_frames=args.max_frames,
                max_groups=args.max_groups,
                min_neighbors=args.min_neighbors,
                max_outlier_ratio=args.max_outlier_ratio,
            )
    except (PointCloudFormatError, FileNotFoundError, ValueError, ImportError) as exc:
        print(f"标定失败: {exc}")
        return 1

    print(render(payload))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入 {out}")
    if args.yaml:
        patch = Path(args.yaml)
        patch.parent.mkdir(parents=True, exist_ok=True)
        patch.write_text(render_yaml(payload), encoding="utf-8")
        print(f"建议补丁已写入 {patch}（需人工评审后合并，不会自动生效）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
