# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""训练侧数据供给：把数据集压成「行区间索引」，再按帧预算组批并预取读取。

为什么单独一层：质检链路的用法是「扫一遍全量、逐集给结论」，训练是「反复采样、
随机读、多 worker 预取」。两者共用 loader 的元数据解析，但绝不复用「整表进内存」
的读法——数据规模上去后，能否只读需要的列、只读需要的那几行，直接决定 GPU 会不会
饿死。这一层只做数据供给，不含任何 torch / webdataset 依赖，也不解码视频。

三层结构，各自可单独用：

    TrainingIndex   构建一次落盘：每集 → 行区间（文件/偏移/长度）+ 视频窗口 + 任务
    plan_batches    按帧预算把 episode 组成 batch；分片内乱序、分片间整块推进
    PrefetchReader  线程池提前读下一批；行组合并 + 行组 LRU 缓存；读放大可量化

索引的构建有两条路，先信任 meta、再用实际行数校验，校验不过就自己扫：

    meta 路径：meta/episodes 里的 dataset_from_index/to_index 本来就是全局行号，
               只要它们「从 0 起、首尾相接、恰好覆盖全部 data 行」就直接换算，
               零额外列扫描（128 万行省下约 10MB 的单列 IO）。
    扫描路径：逐文件只读 episode_index 一列，按相邻变化切段。meta 缺失、被截断、
               或经过手工拼接时走这条，慢一点但结论永远和磁盘一致。

meta 为什么必须校验：清洗链路会重写 parquet 并重排 episode，如果只信 meta 里的
from/to，会读到错位的行——训练上表现为「state 和 action 差了几帧」，几乎无法排查。
宁可多扫一列，也不要静默错位。

用法：

    python -m pipeline.supply build --dataset outputs/run_1/cleaned_dataset
    python -m pipeline.supply stats --dataset outputs/run_1/cleaned_dataset

    from pipeline.supply import TrainingIndex, plan_batches, PrefetchReader

    index = TrainingIndex.build("outputs/run_1/cleaned_dataset")
    reader = PrefetchReader(index, columns=["observation.state", "action"])
    for batch in reader.iter_batches(plan_batches(index, batch_frames=1024, shuffle=True)):
        states, actions = batch.table["observation.state"], batch.table["action"]
"""

from __future__ import annotations

import argparse
import bisect
import json
import logging
import random
import sys
import threading
from collections import OrderedDict, deque
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

LOG = logging.getLogger(__name__)

#: 索引文件名（落在 --out 目录下）；与 quality_manifest.json 同级但用途不同：
#: 那份记增量质检结论，这份记训练读取计划
INDEX_FILENAME = "supply_index.json"

#: 索引格式版本；字段变动时递增，旧索引会被拒绝并要求重建
INDEX_SCHEMA_VERSION = 1

#: 默认 batch 帧预算。1024 帧 × 7 维 float32 ≈ 28KB 的 state，配合 prefetch=4
#: 大约几十 KB～几 MB 的在途数据，串行读盘也能喂满单卡
DEFAULT_BATCH_FRAMES = 1024

#: 默认缓存的 row group 个数。缓存的是「已解码的 arrow Table」，
#: 不是文件句柄，所以上限按个数而不是字节更可控（单组大小由写盘时的 row_group_size 定）
DEFAULT_CACHE_ROW_GROUPS = 32


class SupplyError(RuntimeError):
    """无法为训练侧构建供给计划（目录结构或索引本身不可用）。"""


# --------------------------------------------------------------------------- 数据结构


@dataclass(frozen=True)
class RowSpan:
    """一段连续的行：``file`` 里从 ``offset`` 起 ``length`` 行。

    绝大多数 episode 只有一段。同一集被切成多段 take 且写盘时交错排布时才会有多段，
    读取侧按段顺序拼接，语义上仍是一整条轨迹。
    """

    file: str
    offset: int
    length: int

    @property
    def end(self) -> int:
        return self.offset + self.length

    def to_dict(self) -> dict[str, Any]:
        return {"file": self.file, "offset": self.offset, "length": self.length}


@dataclass(frozen=True)
class FileChunk:
    """一个 data/*.parquet 分片在全局行空间里的位置，以及它内部的 row group 划分。

    ``row_groups`` 存的是每个 row group 的行数：训练读取按 row group 定位，
    但 episode 的行区间是文件内偏移，两者靠这里的行数表换算。
    """

    path: str
    start: int
    rows: int
    row_groups: tuple[int, ...]
    size_bytes: int = 0

    @property
    def end(self) -> int:
        return self.start + self.rows

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "start": self.start,
            "rows": self.rows,
            "row_groups": list(self.row_groups),
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class EpisodeEntry:
    """一条训练样本序列：episode 编号 + 若干行区间 + 视频窗口 + 任务文本。"""

    episode_index: int
    spans: tuple[RowSpan, ...]
    tasks: str = ""
    #: 相机 -> {"path", "from_timestamp", "to_timestamp"}；无视频或无法定位时为空
    video: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return sum(span.length for span in self.spans)

    @property
    def primary_file(self) -> str:
        return self.spans[0].file if self.spans else ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_index": self.episode_index,
            "spans": [span.to_dict() for span in self.spans],
            "tasks": self.tasks,
            "video": self.video,
        }


@dataclass
class TrainingIndex:
    """训练侧索引：只描述「数据在哪」，不含任何数据本身。"""

    root: Path
    files: tuple[FileChunk, ...]
    episodes: tuple[EpisodeEntry, ...]
    columns: tuple[str, ...] = ()
    fps: float = 30.0
    codebase_version: str = "unknown"
    #: 行区间来自 meta 还是逐文件扫描（"meta" / "scan"），排查错位时先看这个
    index_source: str = "scan"
    #: 构建期发现但未中断的问题（坏分片、meta 缺集、视频不可定位等）
    warnings: list[str] = field(default_factory=list)
    schema_version: int = INDEX_SCHEMA_VERSION

    # ------------------------------------------------------------------ 查询
    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    @property
    def num_frames(self) -> int:
        return sum(entry.length for entry in self.episodes)

    @property
    def total_bytes(self) -> int:
        return sum(chunk.size_bytes for chunk in self.files)

    def episode(self, episode_index: int) -> EpisodeEntry:
        for entry in self.episodes:
            if entry.episode_index == episode_index:
                return entry
        raise KeyError(f"索引里没有 episode {episode_index}")

    def chunk(self, path: str) -> FileChunk:
        for chunk in self.files:
            if chunk.path == path:
                return chunk
        raise KeyError(f"索引里没有分片 {path}")

    def summary(self) -> dict[str, Any]:
        """索引概况：给 CLI 打印、给报告引用都够用，不做逐集枚举。"""
        per_file: dict[str, int] = {}
        for entry in self.episodes:
            per_file[entry.primary_file] = per_file.get(entry.primary_file, 0) + 1
        lengths = [entry.length for entry in self.episodes]
        videos = sum(1 for entry in self.episodes if entry.video)
        return {
            "root": str(self.root),
            "codebase_version": self.codebase_version,
            "index_source": self.index_source,
            "num_episodes": self.num_episodes,
            "num_frames": self.num_frames,
            "num_files": len(self.files),
            "total_bytes": self.total_bytes,
            "episodes_per_file": per_file,
            "episode_frames": {
                "min": min(lengths) if lengths else 0,
                "max": max(lengths) if lengths else 0,
                "mean": round(sum(lengths) / len(lengths), 2) if lengths else 0.0,
            },
            "episodes_with_video": videos,
            "warnings": list(self.warnings),
        }

    # ------------------------------------------------------------------ 序列化
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "root": str(self.root),
            "codebase_version": self.codebase_version,
            "fps": self.fps,
            "index_source": self.index_source,
            "columns": list(self.columns),
            "files": [chunk.to_dict() for chunk in self.files],
            "episodes": [entry.to_dict() for entry in self.episodes],
            "warnings": list(self.warnings),
        }

    def save(self, path: str | Path) -> Path:
        """落盘为 JSON；传目录（或没有后缀的路径）时自动拼 INDEX_FILENAME。

        选 JSON 不选 parquet：索引条数 = episode 数（万级），体积几百 KB，
        需要的是「能 diff、能人眼查错位」，而不是读取速度。
        """
        target = Path(path).expanduser()
        if target.is_dir() or target.suffix == "":
            target = target / INDEX_FILENAME
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return target

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, root: str | Path | None = None) -> TrainingIndex:
        version = int(payload.get("schema_version", 0))
        if version != INDEX_SCHEMA_VERSION:
            raise SupplyError(
                f"索引格式版本 {version} 与当前实现 {INDEX_SCHEMA_VERSION} 不一致，请用 build 重建"
            )
        base = Path(root).expanduser().resolve() if root else Path(payload.get("root", "")).resolve()
        files = tuple(
            FileChunk(
                path=str(item["path"]),
                start=int(item["start"]),
                rows=int(item["rows"]),
                row_groups=tuple(int(x) for x in item.get("row_groups") or ()),
                size_bytes=int(item.get("size_bytes") or 0),
            )
            for item in payload.get("files") or []
        )
        episodes = []
        for item in payload.get("episodes") or []:
            spans = tuple(
                RowSpan(file=str(s["file"]), offset=int(s["offset"]), length=int(s["length"]))
                for s in item.get("spans") or []
            )
            episodes.append(
                EpisodeEntry(
                    episode_index=int(item["episode_index"]),
                    spans=spans,
                    tasks=str(item.get("tasks") or ""),
                    video=dict(item.get("video") or {}),
                )
            )
        return cls(
            root=base,
            files=files,
            episodes=tuple(episodes),
            columns=tuple(str(c) for c in payload.get("columns") or ()),
            fps=float(payload.get("fps") or 30.0),
            codebase_version=str(payload.get("codebase_version") or "unknown"),
            index_source=str(payload.get("index_source") or "scan"),
            warnings=[str(w) for w in payload.get("warnings") or []],
            schema_version=version,
        )

    @classmethod
    def load(cls, path: str | Path, *, root: str | Path | None = None) -> TrainingIndex:
        source = Path(path).expanduser()
        if source.is_dir():
            source = source / INDEX_FILENAME
        if not source.is_file():
            raise SupplyError(f"索引文件不存在: {source}（先运行 build_index）")
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SupplyError(f"{source} 不是合法 JSON: {exc}") from exc
        return cls.from_dict(payload, root=root)

    # ------------------------------------------------------------------ 构建
    @classmethod
    def build(
        cls,
        dataset_root: str | Path,
        *,
        out: str | Path | None = None,
        use_meta_offsets: bool = True,
    ) -> TrainingIndex:
        """扫描数据集并构建索引；``out`` 给定时顺带落盘。

        Args:
            dataset_root: LeRobot v3 / v2.1 数据集根目录（含 meta/info.json）。
            out: 索引文件路径，或目录（自动拼 INDEX_FILENAME）。None 表示只要内存对象。
            use_meta_offsets: 允许信任 meta 的全局行号（默认开，但仍会校验）。
        """
        from .loader import load_dataset

        root = Path(dataset_root).expanduser().resolve()
        # 流式模式：只读 meta + 每文件的 episode_index/index 两列，不碰 state/action
        try:
            view = load_dataset(root, load_frames=False)
        except Exception as exc:  # noqa: BLE001 - 统一收敛成供给层的错误类型，便于调用方捕获
            raise SupplyError(f"无法加载数据集 {root}: {exc}") from exc
        warnings: list[str] = []

        chunks = _scan_chunks(root, view.data_files, warnings)
        if not chunks:
            raise SupplyError(f"{root} 下没有可读的 data/*.parquet")

        entries: list[EpisodeEntry] | None = None
        source = "scan"
        if use_meta_offsets:
            entries = _entries_from_meta(view, chunks, warnings)
            if entries is not None:
                source = "meta"
            else:
                LOG.info("meta 的全局行号无法覆盖全部分片行，回退逐文件扫描 episode_index")
        if entries is None:
            entries = _entries_from_scan(root, chunks, view, warnings)

        index = cls(
            root=root,
            files=tuple(chunks),
            episodes=tuple(entries),
            columns=tuple(view.column_names),
            fps=float(view.fps),
            codebase_version=str(view.codebase_version),
            index_source=source,
            warnings=warnings,
        )
        if not index.episodes:
            raise SupplyError(f"{root} 没有解析出任何 episode 行区间")
        missing = index.num_frames < sum(chunk.rows for chunk in chunks)
        if missing:
            index.warnings.append(
                f"索引只覆盖 {index.num_frames} 行，分片共 {sum(c.rows for c in chunks)} 行"
            )
        if out is not None:
            index.save(out)
        LOG.info(
            "训练侧索引就绪：%d 个 episode / %d 帧 / %d 个分片（行区间来源 %s）",
            index.num_episodes, index.num_frames, len(index.files), index.index_source,
        )
        return index


# --------------------------------------------------------------------------- 索引构建细节


def _relpath(path: Path, root: Path) -> str:
    """索引里一律存相对路径：数据集整体搬走后索引仍然可用。"""
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _scan_chunks(
    root: Path, data_files: Sequence[Path], warnings: list[str]
) -> list[FileChunk]:
    """读每个分片的行数与 row group 划分（只读 parquet footer，不解码数据）。"""
    chunks: list[FileChunk] = []
    start = 0
    for path in data_files:
        try:
            parquet = pq.ParquetFile(path)
            metadata = parquet.metadata
        except Exception as exc:  # noqa: BLE001 - 坏分片记录后跳过，不让整批供给失败
            warnings.append(f"跳过不可读分片 {path.name}: {exc}")
            LOG.warning("跳过不可读分片 %s: %s", path.name, exc)
            continue
        groups = tuple(int(metadata.row_group(i).num_rows) for i in range(metadata.num_row_groups))
        rows = sum(groups) if groups else int(metadata.num_rows)
        chunks.append(
            FileChunk(
                path=_relpath(path, root),
                start=start,
                rows=rows,
                row_groups=groups,
                size_bytes=int(path.stat().st_size) if path.is_file() else 0,
            )
        )
        start += rows
    return chunks


def _entries_from_meta(
    view: Any, chunks: Sequence[FileChunk], warnings: list[str]
) -> list[EpisodeEntry] | None:
    """尝试用 meta 的全局行号直接换算行区间；校验不通过返回 None 交给扫描路径。

    校验四条，缺一条就放弃：
      1. 每集都能拿到 dataset_from_index 与 length；
      2. 有 dataset_to_index 时它必须等于 from + length（meta 内部自洽）；
      3. 首集从 0 开始、按起点排序后首尾相接（不允许空洞或重叠）；
      4. 末尾恰好等于全部分片的行数。
    4 是必须的：清洗后只重写了部分分片时，meta 的 to_index 往往还停在旧总行数上，
    只校验「首尾相接」会放过这类整体错位。
    2 和 4 一起用，才能同时挡住「内部矛盾」和「和磁盘不一致」两种错位。
    """
    raw = getattr(view, "episodes_raw", None)
    if raw is None or len(raw) == 0 or "episode_index" not in raw.columns:
        return None
    if "dataset_from_index" not in raw.columns or "length" not in raw.columns:
        return None

    total_rows = sum(chunk.rows for chunk in chunks)
    has_to_index = "dataset_to_index" in raw.columns
    rows: list[tuple[int, int, int]] = []  # (from, length, meta episode_index)
    for _, row in raw.iterrows():
        try:
            from_index = int(row["dataset_from_index"])
            length = int(row["length"])
            episode_index = int(row["episode_index"])
            if has_to_index and int(row["dataset_to_index"]) != from_index + length:
                return None
        except (TypeError, ValueError):
            return None
        if length <= 0 or from_index < 0:
            return None
        rows.append((from_index, length, episode_index))

    rows.sort()
    cursor = 0
    for from_index, length, _ in rows:
        if from_index != cursor:
            return None
        cursor += length
    if cursor != total_rows:
        return None

    # 同一 episode 多行（多段 take）：行区间本就相邻，合并成一段即可
    merged: dict[int, tuple[int, int]] = {}
    for from_index, length, episode_index in rows:
        low, high = merged.get(episode_index, (from_index, from_index + length))
        merged[episode_index] = (min(low, from_index), max(high, from_index + length))

    entries: list[EpisodeEntry] = []
    for episode_index in sorted(merged):
        from_index, to_index = merged[episode_index]
        spans = _spans_of(chunks, from_index, to_index - from_index)
        if not spans:
            warnings.append(f"episode {episode_index} 的行区间落在索引之外，已跳过")
            continue
        entries.append(
            EpisodeEntry(
                episode_index=episode_index,
                spans=spans,
                tasks=_task_text(view, episode_index),
                video=_video_windows(view, episode_index, warnings),
            )
        )
    return entries or None


def _entries_from_scan(
    root: Path, chunks: Sequence[FileChunk], view: Any, warnings: list[str]
) -> list[EpisodeEntry]:
    """逐文件只读 episode_index 一列，按相邻变化切段。

    这是索引的「真值」来源：只依赖磁盘上实际的行顺序，meta 说什么都不影响。
    """
    spans: dict[int, list[RowSpan]] = {}
    for chunk in chunks:
        path = root / chunk.path
        try:
            table = pq.read_table(path, columns=["episode_index"])
            values = table.column("episode_index").to_numpy(zero_copy_only=False)
        except Exception as exc:  # noqa: BLE001 - 与 _scan_chunks 口径一致
            warnings.append(f"扫描 {chunk.path} 失败，该分片行区间缺失: {exc}")
            LOG.warning("扫描 %s 的 episode_index 失败: %s", chunk.path, exc)
            continue
        if len(values) == 0:
            continue
        # 相邻变化点即段边界：episode 在文件内总是连续写出的，
        # 一次 unique + 差分就够，不需要排序或全量哈希
        breaks = _change_points(values)
        start = 0
        for stop in [*breaks, len(values)]:
            episode_index = int(values[start])
            spans.setdefault(episode_index, []).append(
                RowSpan(file=chunk.path, offset=start, length=stop - start)
            )
            start = stop

    entries: list[EpisodeEntry] = []
    for episode_index in sorted(spans):
        # 同一文件里相邻的段合并，避免索引里出现同一集的碎片
        merged = _merge_spans(spans[episode_index])
        entries.append(
            EpisodeEntry(
                episode_index=episode_index,
                spans=merged,
                tasks=_task_text(view, episode_index),
                video=_video_windows(view, episode_index, warnings),
            )
        )
    return entries


def _change_points(values: Any) -> list[int]:
    """返回「值发生变化」的下标（numpy 不可用时退回纯 Python 比较）。"""
    try:
        import numpy as np

        array = np.asarray(values)
        if array.size <= 1:
            return []
        return (np.flatnonzero(array[1:] != array[:-1]) + 1).tolist()
    except Exception:  # noqa: BLE001 - 极端环境下退化为逐行比较，不影响正确性
        return [i for i in range(1, len(values)) if values[i] != values[i - 1]]


def _merge_spans(spans: list[RowSpan]) -> tuple[RowSpan, ...]:
    merged: list[RowSpan] = []
    for span in spans:
        if merged and merged[-1].file == span.file and merged[-1].end == span.offset:
            last = merged[-1]
            merged[-1] = RowSpan(last.file, last.offset, last.length + span.length)
        else:
            merged.append(span)
    return tuple(merged)


def _spans_of(chunks: Sequence[FileChunk], from_index: int, length: int) -> tuple[RowSpan, ...]:
    """把全局行区间换算成跨分片的行区间列表。"""
    spans: list[RowSpan] = []
    cursor = from_index
    remaining = length
    for chunk in chunks:
        if remaining <= 0:
            break
        if chunk.end <= cursor:
            continue
        if chunk.start > cursor:
            # 空洞：全局行号在这里断开，说明 meta 与实际分片不一致
            return ()
        offset = cursor - chunk.start
        take = min(remaining, chunk.rows - offset)
        if take > 0:
            spans.append(RowSpan(file=chunk.path, offset=offset, length=take))
            cursor += take
            remaining -= take
    return tuple(spans) if remaining <= 0 else ()


def _task_text(view: Any, episode_index: int) -> str:
    try:
        return str(view.task_of(episode_index) or "")
    except Exception:  # noqa: BLE001 - 任务文本缺失不影响训练读取
        return ""


def _video_windows(view: Any, episode_index: int, warnings: list[str]) -> dict[str, dict[str, Any]]:
    """每集每个相机的视频定位：文件 + 时间窗。

    训练侧不解码视频，只把「该去哪 seek」交出去。定位失败不报错也不猜：
    该相机在索引里直接缺席，下游按「无视觉」处理，避免读错窗口。
    """
    out: dict[str, dict[str, Any]] = {}
    try:
        cameras = list(view.video_features)
    except Exception:  # noqa: BLE001
        return out
    for camera in cameras:
        try:
            located = view.video_location(camera, episode_index)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"episode {episode_index} 相机 {camera} 视频定位异常: {exc}")
            continue
        if not located:
            continue
        path, from_ts, to_ts = located
        out[camera] = {
            "path": _relpath(Path(path), Path(view.root)),
            "from_timestamp": float(from_ts),
            "to_timestamp": float(to_ts),
        }
    return out


# --------------------------------------------------------------------------- 组批


@dataclass(frozen=True)
class BatchPlan:
    """一个 batch 的读取计划：读哪些 episode 的哪些行。"""

    episodes: tuple[EpisodeEntry, ...]
    frames: int

    @property
    def episode_indices(self) -> tuple[int, ...]:
        return tuple(entry.episode_index for entry in self.episodes)


def plan_batches(
    index: TrainingIndex,
    *,
    batch_frames: int = DEFAULT_BATCH_FRAMES,
    shuffle: bool = False,
    seed: int = 0,
    drop_last: bool = False,
    file_affinity: bool = True,
) -> list[BatchPlan]:
    """按帧预算把 episode 组成 batch。

    Args:
        batch_frames: 每个 batch 的目标帧数。单个 episode 超预算时独占一个 batch——
            绝不从中间切开，否则训练拿到的是「半条轨迹」，动作的前因后果就断了。
        shuffle: 是否打乱顺序（每个 epoch 用 seed 派生，换 epoch 才不会重复同一顺序）。
        seed: 随机源；同样的 (seed, index) 一定得到同样的顺序，便于复现和断点续训。
        drop_last: 丢掉帧数不足预算的尾批，避免变长 batch 造成最后一步梯度异常。
        file_affinity: 打乱时以「分片」为最小单位整体推进，分片内再乱序。

            这是 IO 侧最关键的一步：全量随机会让每批都跨多个文件、把顺序读变成
            随机读，HDD / 网络盘上吞吐能掉一个量级。按分片成块打乱既保证 epoch 间
            顺序不同，又让同一分片的数据在一次扫描里被连续消费。
    """
    if batch_frames <= 0:
        raise ValueError("batch_frames 必须为正数")
    entries = list(index.episodes)
    if not entries:
        return []

    if shuffle:
        rng = random.Random(seed)
        if file_affinity:
            by_file: dict[str, list[EpisodeEntry]] = OrderedDict()
            for entry in entries:
                by_file.setdefault(entry.primary_file, []).append(entry)
            order = list(by_file)          # 已按分片全局行号排好，保持稳定基线
            rng.shuffle(order)
            entries = []
            for path in order:
                group = by_file[path]
                rng.shuffle(group)
                entries.extend(group)
        else:
            rng.shuffle(entries)

    plans: list[BatchPlan] = []
    current: list[EpisodeEntry] = []
    frames = 0
    for entry in entries:
        current.append(entry)
        frames += entry.length
        if frames >= batch_frames:
            plans.append(BatchPlan(tuple(current), frames))
            current, frames = [], 0
    if current:
        tail = BatchPlan(tuple(current), frames)
        if not (drop_last and len(plans) and tail.frames < batch_frames):
            plans.append(tail)
    return plans


# --------------------------------------------------------------------------- 读取


@dataclass
class IoStats:
    """一次读批的 IO 账：读了多少行、用了多少 row group、命中多少缓存。

    ``amplification`` 是最有用的一个数：为交出 N 行实际读了多少行。理想值 1.0，
    大于 1 说明同一 row group 被不同 episode 反复读、或 episode 边界把整组拖进来。
    """

    row_group_reads: int = 0
    cache_hits: int = 0
    rows_read: int = 0
    rows_emitted: int = 0
    bytes_read: int = 0

    @property
    def amplification(self) -> float:
        return round(self.rows_read / self.rows_emitted, 3) if self.rows_emitted else 0.0

    def merge(self, other: IoStats) -> None:
        self.row_group_reads += other.row_group_reads
        self.cache_hits += other.cache_hits
        self.rows_read += other.rows_read
        self.rows_emitted += other.rows_emitted
        self.bytes_read += other.bytes_read

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_group_reads": self.row_group_reads,
            "cache_hits": self.cache_hits,
            "rows_read": self.rows_read,
            "rows_emitted": self.rows_emitted,
            "bytes_read": self.bytes_read,
            "amplification": self.amplification,
        }


@dataclass
class FrameBatch:
    """一个已读进内存的 batch。

    ``table`` 是 episode 顺序拼接的结果；``ranges`` 给出每个 episode 在其中的行区间，
    按区间切片就得到单条轨迹（训练侧通常按轨迹裁窗口，而不是跨集拼接）。
    """

    table: pa.Table
    episode_indices: tuple[int, ...]
    ranges: tuple[tuple[int, int], ...]
    frames: int
    io: IoStats = field(default_factory=IoStats)

    def episode_table(self, position: int) -> pa.Table:
        start, stop = self.ranges[position]
        return self.table.slice(start, stop - start)


@dataclass
class _Inflight:
    """一个正在读取中的 row group：等待者在事件上等结果，避免重复读盘。"""

    done: threading.Event = field(default_factory=threading.Event)
    table: pa.Table | None = None
    error: BaseException | None = None


class PrefetchReader:
    """带线程预取与行组缓存的分片读取器。

    三条优化各自独立，可以单独关掉做对照（基准工具就是这么测的）：

    1. 列裁剪：``columns`` 只读训练真正要的列。向量列（点云/embedding）不连带整表；
    2. 行组合并：同一 batch 内落在同一 row group 的多个 episode，只读一次再切片；
    3. 行组缓存：LRU 保留已解码的 row group，跨 batch / 跨 epoch 命中即零 IO。

    线程而非进程：parquet 读取是 IO 密集且在 pyarrow 里释放 GIL，线程没有 pickle
    和地址空间复制的开销；真要上多机时只需换掉 ``iter_batches`` 的调度，索引与
    组批逻辑不动。
    """

    def __init__(
        self,
        index: TrainingIndex,
        *,
        columns: Sequence[str] | None = None,
        cache_row_groups: int = DEFAULT_CACHE_ROW_GROUPS,
        workers: int = 2,
        prefetch: int = 4,
        root: str | Path | None = None,
    ) -> None:
        self.index = index
        self.root = Path(root).expanduser().resolve() if root else index.root
        self.columns = self._resolve_columns(columns)
        self.cache_row_groups = max(0, int(cache_row_groups))
        self.workers = max(1, int(workers))
        self.prefetch = max(1, int(prefetch))

        self._chunks: dict[str, FileChunk] = {chunk.path: chunk for chunk in index.files}
        self._starts: dict[str, list[int]] = {
            chunk.path: _cumulative(chunk.row_groups) for chunk in index.files
        }
        self._cache: OrderedDict[tuple[str, int], pa.Table] = OrderedDict()
        self._lock = threading.Lock()
        self._bytes_cache: dict[str, list[int]] = {}
        #: 正在读的 row group -> 事件与结果。预取线程很容易同时命中同一个 row group
        #: （同一分片的相邻 batch），不合并就会把同一组并行读 K 次，缓存等于白做。
        self._inflight: dict[tuple[str, int], _Inflight] = {}
        #: 累计 IO 账，供基准/监控读取；单批账在 FrameBatch.io 上
        self.total_io = IoStats()

    def _resolve_columns(self, columns: Sequence[str] | None) -> tuple[str, ...] | None:
        """None 表示全列；指定时必须都在索引里，避免训练侧拿到空表却不报错。"""
        if columns is None:
            return None
        requested = tuple(dict.fromkeys(str(c) for c in columns))
        available = set(self.index.columns)
        missing = [c for c in requested if c not in available]
        if missing:
            raise ValueError(
                f"索引中没有这些列: {missing}；可用列: {sorted(available)}"
            )
        return requested

    # ------------------------------------------------------------------ 单批
    def read_plan(self, plan: BatchPlan) -> FrameBatch:
        """同步读取一个 batch：合并同 row group 的请求，再按 episode 顺序拼回。"""
        stats = IoStats()
        # 请求表：row group -> [(batch 内位置, 组内起止)]，用有序 dict 保读序稳定
        requests: OrderedDict[tuple[str, int], list[tuple[int, int, int]]] = OrderedDict()
        for position, entry in enumerate(plan.episodes):
            for span in entry.spans:
                for row_group, low, high in self._span_slices(span):
                    requests.setdefault((span.file, row_group), []).append(
                        (position, low, high)
                    )

        parts: list[list[pa.Table]] = [[] for _ in plan.episodes]
        for (file, row_group), slices in requests.items():
            table = self._row_group(file, row_group, stats)
            for position, low, high in slices:
                parts[position].append(table.slice(low, high - low))

        ranges: list[tuple[int, int]] = []
        blocks: list[pa.Table] = []
        cursor = 0
        for position in range(len(plan.episodes)):
            block = pa.concat_tables(parts[position]) if parts[position] else _empty_like(self)
            blocks.append(block)
            ranges.append((cursor, cursor + block.num_rows))
            cursor += block.num_rows
        table = pa.concat_tables(blocks) if blocks else _empty_like(self)
        stats.rows_emitted = table.num_rows
        with self._lock:
            self.total_io.merge(stats)
        return FrameBatch(
            table=table,
            episode_indices=plan.episode_indices,
            ranges=tuple(ranges),
            frames=table.num_rows,
            io=stats,
        )

    # ------------------------------------------------------------------ 多批
    def iter_batches(self, plans: Iterable[BatchPlan]) -> Iterator[FrameBatch]:
        """按计划顺序产出 batch，同时预取后面的若干批。

        顺序严格保持：预取用「提交队列 + 按序取结果」，不改变 batch 的先后，
        这样训练侧的同样 seed 必得同样数据顺序，可复现性不受并发影响。
        """
        iterator = iter(plans)
        pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="supply")
        pending: deque[Future[FrameBatch]] = deque()
        try:
            for _ in range(self.prefetch):
                plan = next(iterator, None)
                if plan is None:
                    break
                pending.append(pool.submit(self.read_plan, plan))
            while pending:
                yield pending.popleft().result()
                plan = next(iterator, None)
                if plan is not None:
                    pending.append(pool.submit(self.read_plan, plan))
        finally:
            # 消费方提前 break 时不等在途任务跑完：它们的结果已经没人要了
            for future in pending:
                future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ 内部
    def _span_slices(self, span: RowSpan) -> list[tuple[int, int, int]]:
        """行区间 → (row group 序号, 组内起行, 组内止行)。"""
        chunk = self._chunks.get(span.file)
        if chunk is None or not chunk.row_groups:
            return []
        starts = self._starts[span.file]
        first = max(0, bisect.bisect_right(starts, span.offset) - 1)
        last = max(0, bisect.bisect_right(starts, span.end - 1) - 1)
        out: list[tuple[int, int, int]] = []
        for row_group in range(first, min(last, len(chunk.row_groups) - 1) + 1):
            group_start = starts[row_group]
            low = max(span.offset, group_start) - group_start
            high = min(span.end, group_start + chunk.row_groups[row_group]) - group_start
            if high > low:
                out.append((row_group, low, high))
        return out

    def _row_group(self, file: str, row_group: int, stats: IoStats) -> pa.Table:
        key = (file, row_group)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                stats.cache_hits += 1
                return cached
            inflight = self._inflight.get(key)
            if inflight is None:
                # 抢到读取权：登记事件后放开锁，让别的线程在锁外等本次读完
                inflight = _Inflight()
                self._inflight[key] = inflight
                owner = True
            else:
                owner = False

        if not owner:
            # 同一 row group 已有人在读：等它的结果，自己不重复读盘
            inflight.done.wait()
            if inflight.error is not None:
                raise SupplyError(f"读取 {file} 第 {row_group} 个 row group 失败: {inflight.error}")
            stats.cache_hits += 1
            return inflight.table  # type: ignore[return-value]

        try:
            # 磁盘读放在锁外：不同 row group 的预取可以真正并行
            table = self._read_row_group(file, row_group)
        except BaseException as exc:  # noqa: BLE001 - 失败也要唤醒等待者，否则永久阻塞
            with self._lock:
                self._inflight.pop(key, None)
            inflight.error = exc
            inflight.done.set()
            raise
        stats.row_group_reads += 1
        stats.rows_read += table.num_rows
        stats.bytes_read += self._row_group_bytes(file, row_group)
        with self._lock:
            if self.cache_row_groups > 0:
                self._cache[key] = table
                while len(self._cache) > self.cache_row_groups:
                    self._cache.popitem(last=False)
            self._inflight.pop(key, None)
        inflight.table = table
        inflight.done.set()
        return table

    def _read_row_group(self, file: str, row_group: int) -> pa.Table:
        path = self.root / file
        try:
            parquet = pq.ParquetFile(path)
            return parquet.read_row_group(row_group, columns=list(self.columns) if self.columns else None)
        except Exception as exc:  # noqa: BLE001 - 带上下文重抛：训练侧要能看到是哪个分片坏了
            raise SupplyError(f"读取 {file} 第 {row_group} 个 row group 失败: {exc}") from exc

    def _row_group_bytes(self, file: str, row_group: int) -> int:
        """该 row group 的压缩体积，用于算真实读放大（按读入字节而不是请求行数）。"""
        sizes = self._bytes_cache.get(file)
        if sizes is None:
            try:
                metadata = pq.ParquetFile(self.root / file).metadata
                sizes = [
                    sum(metadata.row_group(i).column(j).total_compressed_size
                        for j in range(metadata.row_group(i).num_columns))
                    for i in range(metadata.num_row_groups)
                ]
            except Exception:  # noqa: BLE001 - 统计失败不影响读取
                sizes = []
            self._bytes_cache[file] = sizes
        return int(sizes[row_group]) if 0 <= row_group < len(sizes) else 0

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()


def _cumulative(sizes: Sequence[int]) -> list[int]:
    """row group 行数表 → 每个组的起始行号。"""
    starts: list[int] = []
    total = 0
    for size in sizes:
        starts.append(total)
        total += int(size)
    return starts


def _empty_like(reader: PrefetchReader) -> pa.Table:
    """空 batch 的占位表：schema 与真实读取一致，下游 concat 不会因缺列报错。"""
    path = reader.index.files[0].path if reader.index.files else ""
    try:
        schema = pq.read_schema(reader.root / path)
    except Exception:  # noqa: BLE001
        return pa.table({})
    if reader.columns:
        schema = pa.schema([schema.field(c) for c in reader.columns if c in schema.names])
    return schema.empty_table()


# --------------------------------------------------------------------------- 便捷入口


def load_or_build_index(
    source: str | Path, *, rebuild: bool = False
) -> TrainingIndex:
    """接受「数据集目录」或「索引文件/目录」，能复用就复用，否则构建。"""
    path = Path(source).expanduser().resolve()
    if path.is_file():
        return TrainingIndex.load(path)
    if path.is_dir() and (path / INDEX_FILENAME).is_file() and not rebuild:
        return TrainingIndex.load(path)
    return TrainingIndex.build(path)


def iter_training_batches(
    source: str | Path,
    *,
    columns: Sequence[str] | None = None,
    batch_frames: int = DEFAULT_BATCH_FRAMES,
    shuffle: bool = True,
    seed: int = 0,
    drop_last: bool = False,
    cache_row_groups: int = DEFAULT_CACHE_ROW_GROUPS,
    workers: int = 2,
    prefetch: int = 4,
    reader: PrefetchReader | None = None,
) -> Iterator[FrameBatch]:
    """一站式入口：索引 → 组批 → 预取读取。给脚本/notebook 用，训练框架里可只用下层。"""
    index = reader.index if reader is not None else load_or_build_index(source)
    active = reader or PrefetchReader(
        index,
        columns=columns,
        cache_row_groups=cache_row_groups,
        workers=workers,
        prefetch=prefetch,
    )
    plans = plan_batches(
        index, batch_frames=batch_frames, shuffle=shuffle, seed=seed, drop_last=drop_last
    )
    yield from active.iter_batches(plans)


def video_segments(
    index: TrainingIndex, plan: BatchPlan, *, camera: str | None = None
) -> list[dict[str, Any]]:
    """把 batch 内每个 episode 的视频窗口整理成解码任务（只给位置，不解码）。

    训练侧的多模态 loader 拿到这张表就知道「去哪个文件 seek 哪一段」，
    而不必自己解析 meta。窗口缺失的相机在这里直接缺席。
    """
    out: list[dict[str, Any]] = []
    for entry in plan.episodes:
        for key, window in entry.video.items():
            if camera is not None and key != camera:
                continue
            out.append({
                "episode_index": entry.episode_index,
                "camera": key,
                "path": str(index.root / window["path"]),
                "from_timestamp": window["from_timestamp"],
                "to_timestamp": window["to_timestamp"],
                "num_frames": entry.length,
            })
    return out


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lerobot-data-quality-supply",
        description="构建训练侧数据供给索引（行区间 + 视频窗口），并打印统计",
    )
    parser.add_argument("command", choices=("build", "stats"), help="build 构建并落盘，stats 打印已有索引")
    parser.add_argument("--dataset", default=None, help="数据集根目录（含 meta/info.json）")
    parser.add_argument("--index", default=None, help="已有索引文件（stats 用）")
    parser.add_argument("--out", default=None, help="索引输出路径或目录（默认 <dataset>/../supply）")
    parser.add_argument("--no-meta-offsets", action="store_true",
                        help="不信任 meta 的全局行号，强制逐文件扫描 episode_index")
    parser.add_argument("--json", action="store_true", help="以 JSON 打印统计")
    parser.add_argument("--verbose", "-v", action="store_true", help="输出 DEBUG 日志")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")

    if args.command == "stats":
        if not args.index:
            print("stats 需要 --index（或先用 build 生成索引）")
            return 2
        index = TrainingIndex.load(args.index)
    else:
        if not args.dataset:
            print("build 需要 --dataset")
            return 2
        dataset = Path(args.dataset).expanduser().resolve()
        out = Path(args.out).expanduser() if args.out else dataset.parent / "supply"
        if out.suffix == "":
            out = out / INDEX_FILENAME
        index = TrainingIndex.build(dataset, out=out, use_meta_offsets=not args.no_meta_offsets)
        print(f"索引已写入 {out}")

    summary = index.summary()
    print(json.dumps(summary, ensure_ascii=False, indent=2) if args.json
          else _format_summary(summary))
    return 0


def _format_summary(summary: dict[str, Any]) -> str:
    frames = summary["episode_frames"]
    lines = [
        f"数据集      {summary['root']}",
        f"版本/来源   {summary['codebase_version']} / 行区间来自 {summary['index_source']}",
        f"规模        {summary['num_episodes']} 个 episode / {summary['num_frames']} 帧 / "
        f"{summary['num_files']} 个分片 / {summary['total_bytes'] / (1024 ** 2):.1f} MB",
        f"每集帧数    min={frames['min']} max={frames['max']} mean={frames['mean']}",
        f"带视频      {summary['episodes_with_video']} 个 episode",
    ]
    if summary["warnings"]:
        lines.append("警告        " + "; ".join(summary["warnings"][:5]))
        if len(summary["warnings"]) > 5:
            lines.append(f"            另有 {len(summary['warnings']) - 5} 条")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    sys.exit(main())
