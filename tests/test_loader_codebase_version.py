# -*- coding: utf-8 -*-
"""codebase_version 显式识别的回归测试。

守三件事：已知版本归一成 v2 / v3 家族；未知版本只告警、不阻断读取
（否则格式漂移会被伪装成「字段缺失」）；缺字段按 unknown 处理。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.loader import codebase_family, load_dataset


def _write(root: Path, version: str | None) -> Path:
    """最小可加载数据集：一条 state 特征 + 4 帧，v3 分片布局。"""
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    table = pa.table({
        "observation.state": pa.array([[0.0, 1.0]] * 4, type=pa.list_(pa.float32())),
        "episode_index": pa.array([0, 0, 0, 0], type=pa.int64()),
        "frame_index": pa.array([0, 1, 2, 3], type=pa.int64()),
    })
    pq.write_table(table, root / "data" / "chunk-000" / "file-000.parquet")
    info = {
        "robot_type": "version_robot",
        "fps": 30,
        "total_episodes": 1,
        "total_frames": 4,
        "chunks_size": 1,
        "data_path": "data/chunk-000/file-{file_index:03d}.parquet",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [2]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
        },
    }
    if version is not None:
        info["codebase_version"] = version
    (root / "meta" / "info.json").write_text(
        json.dumps(info, ensure_ascii=False), encoding="utf-8")
    return root


@pytest.mark.parametrize(("version", "family"), [
    ("v2.0", "v2"),
    ("v2.1", "v2"),
    ("V3.0", "v3"),
    ("v3.1", "v3"),
    ("v1.6", "unknown"),
    ("", "unknown"),
])
def test_codebase_family_normalizes(version, family):
    assert codebase_family(version) == family


def test_load_dataset_reports_family(tmp_path: Path):
    view = load_dataset(_write(tmp_path / "v21", "v2.1"))
    assert view.codebase_version == "v2.1"
    assert view.codebase_family == "v2"


def test_unknown_version_warns_but_still_loads(tmp_path: Path, caplog):
    with caplog.at_level(logging.WARNING, logger="pipeline.loader"):
        view = load_dataset(_write(tmp_path / "v99", "v9.9"))
    assert view.codebase_family == "unknown"
    assert view.num_frames == 4          # 不阻断：仍按最新契约读到了数据
    assert any("未识别" in record.message for record in caplog.records)


def test_missing_version_is_unknown(tmp_path: Path):
    view = load_dataset(_write(tmp_path / "noversion", None))
    assert view.codebase_family == "unknown"
