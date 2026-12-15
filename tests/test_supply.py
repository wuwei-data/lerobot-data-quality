"""训练侧供给的单测：索引口径、组批不变量、预取读取与直读一致、IO 计量可信。

重点不是「能跑」，而是三条容易静默错位的硬约束：
  1. 索引的行区间必须和磁盘真实行序一致（meta 错位时必须回退扫描）；
  2. 组批不重不漏，且同样的 seed 必得同样的顺序（可复现）；
  3. 预取/缓存这些并发优化不能改变交给训练的数据内容和顺序。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.supply import (
    INDEX_FILENAME,
    INDEX_SCHEMA_VERSION,
    BatchPlan,
    PrefetchReader,
    SupplyError,
    TrainingIndex,
    iter_training_batches,
    load_or_build_index,
    plan_batches,
    video_segments,
)

from conftest import attach_video, build_dataset, smooth_episode

COLUMNS = ["observation.state", "action"]


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    episodes = {ep: smooth_episode(40, offset=ep * 0.5, seed=ep) for ep in range(6)}
    return build_dataset(tmp_path / "ds", episodes)


def _direct(dataset: Path, episode_index: int, columns: list[str] = COLUMNS) -> pa.Table:
    """不经过任何索引，直接从 parquet 里按 episode_index 过滤出该集。"""
    table = pq.read_table(dataset / "data" / "chunk-000" / "file-000.parquet", columns=[*columns, "episode_index"])
    mask = [int(x) == episode_index for x in table.column("episode_index").to_pylist()]
    return table.filter(pa.array(mask)).select(columns)


def _declare_video(dataset: Path, camera: str) -> None:
    """把相机补进 info.json：video_features 只认这里声明的 dtype=video 特征。"""
    path = dataset / "meta" / "info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["features"][camera] = {"dtype": "video", "shape": [3, 96, 128]}
    info["video_path"] = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    path.write_text(json.dumps(info), encoding="utf-8")


# --------------------------------------------------------------------------- 索引


def test_build_index_from_meta(dataset: Path) -> None:
    """meta 的全局行号能覆盖全部分片时，走 meta 路径且区间首尾相接。"""
    index = TrainingIndex.build(dataset)

    assert index.index_source == "meta"
    assert index.num_episodes == 6
    assert index.num_frames == 240
    assert [entry.episode_index for entry in index.episodes] == list(range(6))
    # 每集独占一段连续行，且下一集紧接上一集
    cursor = 0
    for entry in index.episodes:
        assert len(entry.spans) == 1
        span = entry.spans[0]
        assert span.offset == cursor and span.length == 40
        cursor += span.length
    assert index.columns  # data 侧列名，供列裁剪校验
    assert index.episode(3).length == 40


def test_build_index_falls_back_to_scan_when_meta_is_stale(dataset: Path) -> None:
    """meta 的 to_index 停在旧总行数上时，必须放弃 meta、改扫真实行序。"""
    ep_path = dataset / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    frame = pq.read_table(ep_path).to_pandas()
    frame["dataset_to_index"] = frame["dataset_to_index"] + 7  # 制造整体错位
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), ep_path)

    index = TrainingIndex.build(dataset)

    assert index.index_source == "scan"
    assert index.num_frames == 240
    # 扫描口径下区间仍从 0 起、首尾相接
    assert [entry.spans[0].offset for entry in index.episodes] == [0, 40, 80, 120, 160, 200]


def test_index_roundtrip(dataset: Path, tmp_path: Path) -> None:
    index = TrainingIndex.build(dataset)
    path = index.save(tmp_path / "idx" / INDEX_FILENAME)
    loaded = TrainingIndex.load(path)
    assert loaded.summary()["num_frames"] == index.num_frames
    assert [e.to_dict() for e in loaded.episodes] == [e.to_dict() for e in index.episodes]
    assert loaded.files == index.files


def test_index_rejects_unknown_schema_version(dataset: Path, tmp_path: Path) -> None:
    path = TrainingIndex.build(dataset).save(tmp_path / INDEX_FILENAME)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = INDEX_SCHEMA_VERSION + 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SupplyError):
        TrainingIndex.load(path)


def test_index_spans_survive_multiple_row_groups(dataset: Path) -> None:
    """重写成多个 row group 后，索引与读取都不该受影响（行区间与行组切片是两回事）。"""
    path = dataset / "data" / "chunk-000" / "file-000.parquet"
    pq.write_table(pq.read_table(path), path, row_group_size=16)
    index = TrainingIndex.build(dataset)

    assert len(index.files[0].row_groups) > 1
    reader = PrefetchReader(index, columns=COLUMNS, workers=1, prefetch=1)
    plan = BatchPlan(tuple(index.episodes), index.num_frames)
    batch = reader.read_plan(plan)
    for position, entry in enumerate(plan.episodes):
        assert batch.episode_table(position).equals(_direct(dataset, entry.episode_index))


# --------------------------------------------------------------------------- 组批


def test_plan_batches_covers_all_frames(dataset: Path) -> None:
    index = TrainingIndex.build(dataset)
    plans = plan_batches(index, batch_frames=90)

    assert sum(plan.frames for plan in plans) == 240
    seen = [ep for plan in plans for ep in plan.episode_indices]
    assert sorted(seen) == list(range(6))  # 不重不漏
    # 单集 40 帧 < 预算 90：每批至多两集，且最后一批可以不足预算
    for plan in plans[:-1]:
        assert plan.frames >= 90


def test_plan_batches_drop_last(dataset: Path) -> None:
    index = TrainingIndex.build(dataset)
    plans = plan_batches(index, batch_frames=150, drop_last=True)
    assert all(plan.frames >= 150 for plan in plans)
    assert sum(plan.frames for plan in plans) < 240


def test_plan_batches_is_reproducible_and_shuffles(dataset: Path) -> None:
    index = TrainingIndex.build(dataset)
    order = lambda seed: [ep for plan in plan_batches(index, batch_frames=80, shuffle=True, seed=seed)
                          for ep in plan.episode_indices]
    assert order(11) == order(11)
    assert order(11) != order(0)


def test_plan_batches_keeps_file_affinity(dataset: Path) -> None:
    """file_affinity 下打乱只发生在分片内部：同一分片的 episode 仍成块推进。"""
    index = TrainingIndex.build(dataset)
    plans = plan_batches(index, batch_frames=40, shuffle=True, seed=3, file_affinity=True)
    files = [entry.primary_file for plan in plans for entry in plan.episodes]
    # 本数据集只有一个分片，打乱后分片序列应当仍是一段
    assert len(set(files)) == 1


# --------------------------------------------------------------------------- 读取


def test_reader_matches_direct_read(dataset: Path) -> None:
    index = TrainingIndex.build(dataset)
    reader = PrefetchReader(index, columns=COLUMNS, workers=1, prefetch=1)
    batch = reader.read_plan(BatchPlan(tuple(index.episodes), index.num_frames))

    assert batch.table.column_names == COLUMNS  # 列裁剪生效，没把 episode_index 等附带读进来
    assert batch.frames == 240
    for position, entry in enumerate(index.episodes):
        assert batch.episode_table(position).equals(_direct(dataset, entry.episode_index))


def test_reader_rejects_unknown_column(dataset: Path) -> None:
    index = TrainingIndex.build(dataset)
    with pytest.raises(ValueError, match="索引中没有这些列"):
        PrefetchReader(index, columns=["observation.state", "not_a_column"])


def test_reader_coalesces_row_group_reads(dataset: Path) -> None:
    """同一 batch 里多个 episode 落在同一 row group，只该读一次盘。"""
    index = TrainingIndex.build(dataset)
    reader = PrefetchReader(index, columns=COLUMNS, cache_row_groups=0, workers=1, prefetch=1)
    plan = BatchPlan(tuple(index.episodes[:4]), 160)
    batch = reader.read_plan(plan)

    assert batch.frames == 160
    assert batch.io.row_group_reads == 1
    assert batch.io.rows_read == 240  # 整组 240 行读一次
    assert batch.io.amplification == pytest.approx(1.5)


def test_reader_prefetch_preserves_order(dataset: Path) -> None:
    """并发预取只影响吞吐，不影响交给训练的数据与顺序。"""
    index = TrainingIndex.build(dataset)
    plans = plan_batches(index, batch_frames=80, shuffle=True, seed=5)

    serial = PrefetchReader(index, columns=COLUMNS, cache_row_groups=0, workers=1, prefetch=1)
    parallel = PrefetchReader(index, columns=COLUMNS, cache_row_groups=0, workers=4, prefetch=4)
    left = [(b.episode_indices, b.table) for b in serial.iter_batches(plans)]
    right = [(b.episode_indices, b.table) for b in parallel.iter_batches(plans)]

    assert [x[0] for x in left] == [x[0] for x in right]
    assert all(a[1].equals(b[1]) for a, b in zip(left, right))


def test_reader_cache_makes_second_epoch_free(dataset: Path) -> None:
    """行组缓存命中后第二个 epoch 不应再产生任何 row group 读。"""
    index = TrainingIndex.build(dataset)
    reader = PrefetchReader(index, columns=COLUMNS, cache_row_groups=8, workers=2, prefetch=2)
    plans = plan_batches(index, batch_frames=80, shuffle=True, seed=1)

    list(reader.iter_batches(plans))
    first_epoch_reads = reader.total_io.row_group_reads
    list(reader.iter_batches(plans))

    assert first_epoch_reads == 1  # 全数据集只有一个 row group
    assert reader.total_io.row_group_reads == first_epoch_reads
    assert reader.total_io.cache_hits > 0


def test_iter_training_batches_end_to_end(dataset: Path) -> None:
    batches = list(iter_training_batches(
        dataset, columns=COLUMNS, batch_frames=80, shuffle=True, seed=2, workers=2, prefetch=2
    ))
    assert sum(batch.frames for batch in batches) == 240
    for batch in batches:
        assert batch.table.num_rows == batch.frames
        assert batch.table.column_names == COLUMNS


def test_load_or_build_index_reuses_saved_index(dataset: Path, tmp_path: Path) -> None:
    out = tmp_path / "supply"
    TrainingIndex.build(dataset, out=out)
    assert (out / INDEX_FILENAME).is_file()
    assert load_or_build_index(out).num_episodes == 6
    assert load_or_build_index(out / INDEX_FILENAME).num_episodes == 6


def test_video_segments_carry_window(dataset: Path) -> None:
    camera = "observation.images.top"
    attach_video(dataset, {ep: (ep * 1.0, ep * 1.0 + 1.5) for ep in range(6)}, camera=camera)
    _declare_video(dataset, camera)
    index = TrainingIndex.build(dataset)
    plan = BatchPlan(tuple(index.episodes[:2]), 80)
    segments = video_segments(index, plan)

    assert [s["episode_index"] for s in segments] == [0, 1]
    assert segments[1]["from_timestamp"] == pytest.approx(1.0)
    assert segments[1]["to_timestamp"] == pytest.approx(2.5)
    assert segments[0]["num_frames"] == 40
    assert segments[0]["path"].endswith("file-000.mp4")
    assert video_segments(index, plan, camera="observation.images.wrist") == []


def test_missing_dataset_raises(tmp_path: Path) -> None:
    with pytest.raises(SupplyError):
        TrainingIndex.build(tmp_path / "nope")


def test_numpy_is_optional_for_change_points() -> None:
    """change_points 在 numpy 缺失时要退化为纯 Python 比较，而不是静默返回空。"""
    spec = importlib.util.find_spec("pipeline.supply")
    assert spec is not None
    from pipeline.supply import _change_points

    assert _change_points(np.array([0, 0, 1, 1, 1, 2])) == [2, 5]
    assert _change_points([0, 0, 1]) == [2]
