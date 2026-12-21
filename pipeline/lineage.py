# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""数据血缘：把磁盘上的运行产物还原成「谁由谁产生」的有向图。

为什么需要这一层：本项目的每个阶段只写自己的文件，模块之间没有数据库外键。
「这份 cleaned_dataset 是哪次运行、从哪个原始数据集、哪一版快照来的」只能靠
目录结构和文件名去猜。这里把「猜」的过程固定成一套可复现规则，产物是节点表
和边表，可以直接 SQL 查、也可以渲染成图。

链路：

    采集批次(ledger) → 原始数据集(JSON 里的 dataset_path) → 质检运行(run_summary.json)
        → 报告 / 复核队列 / 清洗产物 → 版本快照(.lrdq/versions/*.json)

数据来源全部是已经在磁盘上的只读文件，不新增埋点、不改动主链路：

    **/run_summary.json       main.py 每次运行写的汇总，含 reports 产物清单
    **/quality_report*.json   质检报告，含 dataset.path 与 dataset.fingerprint
    **/*ledger*.jsonl         ingest 的 append-only 批次记录
    **/.lrdq/versions/*.json  版本快照，含 parent / tree_digest / 文件清单
    **/flywheel_report.json   飞轮轮次聚合

「断链」的判定也在这里：节点里记录了路径是否仍然存在。数据被搬走或删掉之后，
图不会静默断开，而是把那个节点标成 exists=false 并在统计里计数。

用法：

    python -m pipeline.lineage --outputs outputs --format mermaid
    python -m pipeline.lineage --outputs outputs ingest_work --dataset data/gym_xarm
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

LOG = logging.getLogger(__name__)

#: 输出 JSON 的格式版本；节点/边字段变动时递增，便于下游兼容旧文件
#: 2：数据集节点从「仅路径」改为「路径 + 内容指纹」，避免覆盖写后血缘指向新内容
LINEAGE_SCHEMA_VERSION = 2

#: 节点类型 -> 中文名。展示层用它，SQL 里用 kind 英文值做过滤
KIND_LABELS: dict[str, str] = {
    "batch": "采集批次",
    "dataset": "数据集",
    "run": "质检运行",
    "report": "质检报告",
    "review": "复核队列",
    "cleaned": "清洗产物",
    "version": "版本快照",
    "round": "飞轮轮次",
}

#: 画图时的固定顺序：上游在前
KIND_ORDER: dict[str, int] = {kind: i for i, kind in enumerate(KIND_LABELS)}

#: run_summary.reports 的键 -> 节点类型。
#: plots / intermediate 是目录，不是数据链路上的一环，故意不进图。
REPORT_KINDS: dict[str, str] = {
    "quality_report": "report",
    "pointcloud_report": "report",
    "review_queue": "review",
    "pointcloud_review_queue": "review",
    "cleaned_dataset": "cleaned",
    "pointcloud_cleaned_dataset": "cleaned",
}

#: 遍历时跳过的目录：这些目录里的 JSON 不是血缘产物，走进去只会变慢
PRUNE_DIRS = {".git", ".venv", ".venv-smolvla", "__pycache__", "node_modules",
              ".pytest_cache", ".mypy_cache", ".idea"}


# --------------------------------------------------------------------------- 数据结构


@dataclass
class Lineage:
    """一张血缘图的完整快照：节点、边、统计。"""

    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": LINEAGE_SCHEMA_VERSION,
            "stats": self.stats,
            "nodes": self.nodes,
            "edges": self.edges,
        }


class _Builder:
    """收集节点与边，并按 `类型+去重键` 归并。

    同一个文件会被多个来源提到（run_summary 的 reports、ledger 的 report 字段、
    以及 glob 扫描本身），所以节点必须按「规范化绝对路径」去重，否则图上会出现
    三四个同名同路径的孤立节点，血缘就没法看了。
    """

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: dict[tuple[str, str, str], dict[str, Any]] = {}
        #: 输出目录 -> run 节点 id。ledger 里只记 output_dir，run_summary 里只记
        #: run_id，两者必须靠这个索引对上，否则同一个运行会变成两个节点。
        self.run_index: dict[str, str] = {}

    def node(
        self,
        kind: str,
        key: str,
        label: str,
        *,
        path: str | None = None,
        exists: bool | None = None,
        attrs: dict[str, Any] | None = None,
    ) -> str:
        """登记一个节点并返回它的稳定 id（同 kind + 同 key 一定得到同一个 id）。"""
        node_id = f"{kind}:{_short_hash(f'{kind}|{key}')}"
        current = self.nodes.get(node_id)
        if current is None:
            self.nodes[node_id] = {
                "node_id": node_id,
                "kind": kind,
                "kind_label": KIND_LABELS.get(kind, kind),
                "label": label,
                "path": path,
                "exists": exists,
                "attrs": dict(attrs or {}),
            }
            return node_id
        # 已存在：先写者来自更权威的文件（run_summary > 报告 > ledger），
        # 所以属性用 setdefault 合并，不用后者覆盖前者。
        if current.get("path") is None and path:
            current["path"] = path
        if current.get("exists") is None and exists is not None:
            current["exists"] = exists
        for name, value in (attrs or {}).items():
            current["attrs"].setdefault(name, value)
        return node_id

    def edge(self, src: str | None, dst: str | None, relation: str) -> None:
        """登记一条「src --relation--> dst」，自环与空端直接丢弃。"""
        if not src or not dst or src == dst:
            return
        self.edges.setdefault((src, dst, relation), {"src": src, "dst": dst,
                                                     "relation": relation})

    def has_inbound(self, node_id: str) -> bool:
        return any(dst == node_id for _, dst, _ in self.edges)


# --------------------------------------------------------------------------- 工具函数


def _short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def _canonical(path: str | Path) -> str:
    """把路径统一成跨平台可比较的绝对形式，作为节点去重键。

    resolve() 在 Windows 上会把大小写和短路径归一，normcase 再抹平大小写差异，
    否则 `G:/data` 与 `g:\\data` 会被当成两个数据集。
    """
    try:
        return os.path.normcase(str(Path(path).expanduser().resolve()))
    except OSError:  # pragma: no cover - 极端路径（超长/权限）退化为原样比较
        return os.path.normcase(str(path))


def _load_json(path: Path) -> dict[str, Any] | None:
    """读 JSON；单份损坏只影响它自己，不让整张图构建失败。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOG.debug("跳过无法解析的 JSON %s: %s", path, exc)
        return None
    return data if isinstance(data, dict) else None


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    """读 JSONL；坏行跳过，与 IngestLedger._load 的容错口径保持一致。"""
    items: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        LOG.debug("跳过无法读取的 JSONL %s: %s", path, exc)
        return items
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            LOG.debug("跳过无法解析的 JSONL 行 %s", path)
            continue
        if isinstance(item, dict):
            items.append(item)
    return items


def _walk(root: Path, match: Callable[[str], bool],
          prune: set[str] = PRUNE_DIRS) -> list[Path]:
    """在 root 下遍历，按文件名过滤。

    不用 root.glob("**/xxx") 是因为 glob 会走进 .venv 这类目录；输出目录通常
    就在仓库里，一次全量遍历会慢到不可接受。os.walk 可以在下降前剪枝。
    """
    found: list[Path] = []
    if not root.is_dir():
        return found
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in prune)
        for name in filenames:
            if match(name):
                found.append(Path(dirpath) / name)
    return sorted(found)


def _dir_exists(path: str | None) -> bool | None:
    """路径是否为真实存在的目录；None 表示这条记录没给路径。"""
    if not path:
        return None
    return Path(path).expanduser().is_dir()


def _dataset_identity(
    path: str | Path,
    fingerprint: str | None = None,
    path_fps: dict[str, set[str]] | None = None,
) -> tuple[str, str | None]:
    """数据集节点的去重键：路径 + 内容指纹。

    只用路径做身份会撒谎：同一个路径被下一次运行覆盖内容后，两个数据集会合并成
    一个节点，图上看起来「这份数据既被 run1 用过又被 run2 用过」，实际上 run1 吃
    的是旧内容。加上指纹后，内容变了就是两个节点——这是可见的噪声，而不是隐形的错误。

    指纹缺失时（版本快照、只有 ledger 的旧产物）退一步：该路径若只观察到一个内容
    版本，就借用它，保证同一份数据不会因为来源不同而分裂成两个节点。
    """
    canonical = _canonical(path)
    resolved = fingerprint
    if not resolved and path_fps:
        known = path_fps.get(canonical, set())
        if len(known) == 1:
            resolved = next(iter(known))
    return (f"{canonical}|{resolved}" if resolved else canonical, resolved)


def _dataset_node(
    builder: "_Builder",
    path: str | Path,
    *,
    fingerprint: str | None = None,
    path_fps: dict[str, set[str]] | None = None,
) -> str:
    """按「路径 + 指纹」登记数据集节点，并把身份依据写进 attrs 供复核。"""
    key, resolved = _dataset_identity(path, fingerprint, path_fps)
    attrs: dict[str, Any] = {"identity": "content" if resolved else "path"}
    if resolved:
        attrs["fingerprint"] = resolved
    return builder.node(
        "dataset", key, Path(str(path)).name,
        path=str(path), exists=_dir_exists(str(path)), attrs=attrs,
    )


def _report_fingerprint(
    reports: dict[str, Any], report_fp: dict[str, str] | None,
) -> str | None:
    """从 run_summary 的产物清单里找回本次运行看到的那个数据集指纹。"""
    if not report_fp:
        return None
    for role in ("quality_report", "pointcloud_report"):
        artifact = reports.get(role)
        if artifact:
            found = report_fp.get(_canonical(str(artifact)))
            if found:
                return found
    return None


def _collect_fingerprints(
    roots: Iterable[Path],
) -> tuple[dict[str, str], dict[str, set[str]]]:
    """预扫描质检报告，建立「报告路径 → 数据集指纹」与「数据集路径 → 指纹集合」。

    必须先扫一遍：run_summary 里只有 dataset_path，没有指纹。若不预扫，run 建
    数据集节点时只能拿到路径，覆盖写之后就会和别的运行合并成同一个节点。
    """
    report_fp: dict[str, str] = {}
    path_fps: dict[str, set[str]] = {}
    for root in roots:
        for path in _walk(root, lambda n: n.startswith("quality_report")
                          and n.endswith(".json")):
            data = _load_json(path)
            if not data:
                continue
            meta = data.get("dataset") or {}
            fingerprint = meta.get("fingerprint")
            if not fingerprint:
                continue
            report_fp[_canonical(path)] = str(fingerprint)
            dataset_path = meta.get("path")
            if dataset_path:
                path_fps.setdefault(_canonical(str(dataset_path)), set()).add(
                    str(fingerprint))
    return report_fp, path_fps


# --------------------------------------------------------------------------- 各来源扫描


def scan_runs(builder: _Builder, roots: Iterable[Path], *,
              report_fp: dict[str, str] | None = None,
              path_fps: dict[str, set[str]] | None = None) -> None:
    """run_summary.json：权威的「一次运行产出了什么」清单。"""
    for root in roots:
        for path in _walk(root, lambda n: n == "run_summary.json"):
            data = _load_json(path)
            if not data:
                continue
            out_dir = str(data.get("output_dir") or path.parent)
            # run_id 全局唯一；缺失时退回输出目录，保证同一目录不会重复建节点
            run_key = str(data.get("run_id") or _canonical(out_dir))
            run_id = builder.node(
                "run", run_key,
                label=Path(out_dir).name or run_key,
                path=out_dir, exists=_dir_exists(out_dir),
                attrs={
                    "run_id": data.get("run_id"),
                    "mode": data.get("mode"),
                    "status": data.get("status"),
                    "exit_code": data.get("exit_code"),
                    "started_at": data.get("started_at"),
                    "elapsed_sec": data.get("elapsed_sec"),
                    "episodes": data.get("episodes"),
                    "frames": data.get("frames"),
                    "config_file": data.get("config_file"),
                    "summary_file": str(path),
                },
            )
            # 登记索引：ledger 后面只拿得到 output_dir，得靠它找回同一个节点
            builder.run_index.setdefault(_canonical(out_dir), run_id)

            dataset_path = data.get("dataset_path")
            if dataset_path:
                # 内容身份取本次运行自己的报告指纹；报告丢了才退回路径身份
                dataset = _dataset_node(
                    builder, dataset_path,
                    fingerprint=_report_fingerprint(
                        data.get("reports") or {}, report_fp),
                    path_fps=path_fps,
                )
                builder.edge(dataset, run_id, "质检")

            for role, artifact in (data.get("reports") or {}).items():
                kind = REPORT_KINDS.get(role)
                if not kind or not artifact:
                    continue  # plots / intermediate 等目录不在数据链路上
                node = builder.node(
                    kind, _canonical(artifact), Path(str(artifact)).name,
                    path=str(artifact), exists=Path(str(artifact)).exists(),
                    attrs={"role": role},
                )
                builder.edge(run_id, node, "产出")


def scan_reports(builder: _Builder, roots: Iterable[Path],
                 path_fps: dict[str, set[str]] | None = None) -> None:
    """quality_report*.json：补上没被 run_summary 提到的报告，并抓数据集指纹。"""
    for root in roots:
        for path in _walk(root, lambda n: n.startswith("quality_report")
                          and n.endswith(".json")):
            data = _load_json(path)
            if not data:
                continue
            dataset_meta = data.get("dataset") or {}
            summary = data.get("summary") or {}
            node = builder.node(
                "report", _canonical(path), path.name,
                path=str(path), exists=True,
                attrs={
                    "generated_at": data.get("generated_at"),
                    "schema_version": data.get("schema_version"),
                    "dataset_fingerprint": dataset_meta.get("fingerprint"),
                    "codebase_version": dataset_meta.get("codebase_version"),
                    "episodes": summary.get("total_episodes"),
                    "frames": summary.get("total_frames"),
                    "disposition": summary.get("disposition"),
                    "health_level": summary.get("health_level"),
                },
            )
            dataset_path = dataset_meta.get("path")
            # 只有「报告没有上游运行」时才直连数据集。否则数据集→运行→报告已经
            # 表达了完整因果，再画一条直连只会让图出现三角形噪声。
            if dataset_path and not builder.has_inbound(node):
                dataset = _dataset_node(
                    builder, dataset_path,
                    fingerprint=dataset_meta.get("fingerprint"),
                    path_fps=path_fps,
                )
                builder.edge(dataset, node, "质检结果")


def scan_ledgers(builder: _Builder, roots: Iterable[Path],
                 path_fps: dict[str, set[str]] | None = None) -> None:
    """ingest_ledger.jsonl：采集批次这一层，以及批次到运行的触发关系。"""
    for root in roots:
        for path in _walk(root, lambda n: n.endswith(".jsonl") and "ledger" in n):
            records = _load_jsonl(path)
            # append-only 下同一指纹可能有多行，最后写入者胜出，与 IngestLedger 一致
            latest: dict[str, dict[str, Any]] = {}
            for record in records:
                fingerprint = record.get("fingerprint")
                if fingerprint:
                    latest[str(fingerprint)] = record

            for fingerprint, record in latest.items():
                flywheel = record.get("flywheel") or {}
                batch = builder.node(
                    "batch", fingerprint,
                    str(record.get("batch") or fingerprint[:12]),
                    path=record.get("dataset_path"),
                    attrs={
                        "status": record.get("status"),
                        "reason": record.get("reason"),
                        "updated_at": record.get("updated_at"),
                        "episodes": record.get("episodes"),
                        "frames": record.get("frames"),
                        "exit_code": record.get("exit_code"),
                        "ledger": str(path),
                        "round": flywheel.get("round"),
                        "policy_version": flywheel.get("policy_version"),
                        "collection_mode": flywheel.get("collection_mode"),
                        "intervention_of": flywheel.get("intervention_of"),
                    },
                )
                dataset_path = record.get("dataset_path")
                if dataset_path:
                    # ledger 里的 fingerprint 是批次指纹（算法与报告指纹不同），
                    # 不能直接当数据集身份用，只能靠「该路径是否只有一个内容版本」回填
                    dataset = _dataset_node(builder, dataset_path, path_fps=path_fps)
                    builder.edge(batch, dataset, "接入")

                round_id = flywheel.get("round")
                if round_id:
                    round_node = builder.node(
                        "round", str(round_id), str(round_id),
                        attrs={"policy_version": flywheel.get("policy_version"),
                               "collection_mode": flywheel.get("collection_mode")},
                    )
                    builder.edge(round_node, batch, "包含")

                out_dir = record.get("output_dir")
                if not out_dir:
                    continue
                # 优先复用 run_summary 建好的节点，保证一个运行只有一个节点
                run_id = builder.run_index.get(_canonical(out_dir))
                if run_id is None:
                    run_id = builder.node(
                        "run", _canonical(out_dir), Path(str(out_dir)).name,
                        path=str(out_dir), exists=_dir_exists(str(out_dir)),
                        attrs={"from_ledger": True},
                    )
                    builder.run_index[_canonical(out_dir)] = run_id
                builder.edge(batch, run_id, "触发")


def scan_flywheel(builder: _Builder, roots: Iterable[Path]) -> None:
    """flywheel_report.json 与 flywheel/<round>.json：给轮次节点补聚合属性。"""
    for root in roots:
        for path in _walk(root, lambda n: n.endswith(".json")):
            # 只认两种布局：<work>/flywheel_report.json 和 <work>/flywheel/<round>.json
            if path.name != "flywheel_report.json" and path.parent.name != "flywheel":
                continue
            data = _load_json(path)
            if not data:
                continue
            round_id = data.get("round")
            if not round_id:
                continue  # 没有轮次标识的旧报告不推断，避免张冠李戴
            builder.node(
                "round", str(round_id), str(round_id),
                path=str(path), exists=True,
                attrs={
                    "policy_versions": data.get("policy_versions"),
                    "batches": data.get("batches"),
                    "episodes": data.get("episodes"),
                    "frames": data.get("frames"),
                    "generated_at": data.get("generated_at"),
                    "report": str(path),
                },
            )


def scan_versions(builder: _Builder, roots: Iterable[Path],
                  datasets: Iterable[Path] = (),
                  path_fps: dict[str, set[str]] | None = None) -> None:
    """`.lrdq/versions/*.json`：内容寻址快照，以及快照之间的父子派生。"""
    candidates: list[Path] = []
    # 数据集显式传入时直接读它的版本库，不必遍历整棵树
    for dataset in datasets:
        candidates.extend(sorted((Path(dataset).expanduser() / ".lrdq" / "versions")
                                 .glob("*.json")))
    # 输出目录里也可能有自建快照（tools/demo.py 的演练），一并扫进来
    for root in roots:
        found = _walk(root, lambda n: n.endswith(".json"),
                      prune=PRUNE_DIRS - {".lrdq"})
        candidates.extend(p for p in found if p.parent.name == "versions"
                          and p.parent.parent.name == ".lrdq")

    by_dataset: dict[str, dict[str, str]] = {}
    pending_parent: list[tuple[str, str, str]] = []  # (数据集键, 父版本号, 子节点 id)

    for path in sorted(set(candidates)):
        record = _load_json(path)
        if not record:
            continue
        version_id = str(record.get("version_id") or path.stem)
        # 快照文件的布局是 <dataset>/.lrdq/versions/<id>.json
        dataset_root = path.parents[2]
        dataset_key = _canonical(dataset_root)
        dataset = _dataset_node(builder, dataset_root, path_fps=path_fps)
        node = builder.node(
            "version", f"{dataset_key}#{version_id}", version_id,
            path=str(path), exists=True,
            attrs={
                "dataset": str(dataset_root),
                "created_at": record.get("created_at"),
                "note": record.get("note"),
                "parent": record.get("parent"),
                "tree_digest": record.get("tree_digest"),
                "file_count": record.get("file_count"),
                "total_bytes": record.get("total_bytes"),
                "params": record.get("params") or {},
            },
        )
        builder.edge(dataset, node, "快照")
        by_dataset.setdefault(dataset_key, {})[version_id] = node
        parent = record.get("parent")
        if parent:
            pending_parent.append((dataset_key, str(parent), node))

    # 父子边要等所有版本都登记完再连：父版本可能排在子版本后面
    for dataset_key, parent_id, child in pending_parent:
        parent_node = by_dataset.get(dataset_key, {}).get(parent_id)
        if parent_node:
            builder.edge(parent_node, child, "派生")
        else:
            LOG.debug("版本 %s 的父版本 %s 不在本地，跳过父子边", child, parent_id)


# --------------------------------------------------------------------------- 图构建


def build(
    outputs: str | Path | Iterable[str | Path],
    *,
    datasets: str | Path | Iterable[str | Path] | None = None,
) -> Lineage:
    """从输出目录（可多个）构建血缘图。找不到任何产物时返回空图，不报错。"""
    roots = [Path(p).expanduser() for p in _as_list(outputs) if p]
    dataset_roots = [Path(p).expanduser() for p in _as_list(datasets) if p]

    builder = _Builder()
    # 先收集所有报告的指纹：run_summary 只有路径、没有指纹，不预扫的话，
    # 同一路径换过内容的两次运行会被合并成同一个数据集节点
    report_fp, path_fps = _collect_fingerprints(roots)
    # 顺序有讲究：run_summary 最权威，先扫；它建好的 run 节点会被 ledger 复用
    scan_runs(builder, roots, report_fp=report_fp, path_fps=path_fps)
    scan_reports(builder, roots, path_fps=path_fps)
    scan_ledgers(builder, roots, path_fps=path_fps)
    scan_flywheel(builder, roots)
    scan_versions(builder, roots, dataset_roots, path_fps=path_fps)

    nodes = sorted(builder.nodes.values(),
                   key=lambda n: (KIND_ORDER.get(n["kind"], 99), n["label"], n["node_id"]))
    edges = sorted(builder.edges.values(),
                   key=lambda e: (e["relation"], e["src"], e["dst"]))
    return Lineage(nodes=nodes, edges=edges, stats=_stats(nodes, edges, path_fps))


def _as_list(value: str | Path | Iterable[str | Path] | None) -> list[str | Path]:
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [value]
    return list(value)


def _stats(nodes: list[dict[str, Any]], edges: list[dict[str, Any]],
           path_fps: dict[str, set[str]] | None = None) -> dict[str, Any]:
    """统计：节点/边的分布，加上血缘最该关心的三个缺口——断链、孤立、身份冲突。"""
    by_kind = Counter(node["kind"] for node in nodes)
    by_relation = Counter(edge["relation"] for edge in edges)
    incoming = {edge["dst"] for edge in edges}
    dangling = [node for node in nodes if node.get("exists") is False]
    # 没有任何上游的产物说明它的运行记录丢了，无法从血缘上回答「它从哪来」
    orphan = [node for node in nodes
              if node["kind"] in ("report", "review", "cleaned")
              and node["node_id"] not in incoming]
    # 同一路径观察到多个指纹 = 数据被覆盖过。此时血缘必须拆成多个数据集节点，
    # 否则旧运行的边会指向新内容——不报警的撒谎，比断链危险得多
    conflicts = {path: sorted(fps) for path, fps in (path_fps or {}).items()
                 if len(fps) > 1}
    return {
        "schema_version": LINEAGE_SCHEMA_VERSION,
        "nodes": len(nodes),
        "edges": len(edges),
        "by_kind": dict(sorted(by_kind.items())),
        "by_relation": dict(sorted(by_relation.items())),
        "dangling": len(dangling),
        "dangling_nodes": [{"node_id": n["node_id"], "kind": n["kind"],
                            "label": n["label"], "path": n["path"]} for n in dangling],
        "orphan_artifacts": len(orphan),
        "orphan_nodes": [{"node_id": n["node_id"], "kind": n["kind"],
                          "label": n["label"]} for n in orphan],
        "dataset_identity_conflicts": len(conflicts),
        "dataset_conflicts": [{"path": path, "fingerprints": fps}
                              for path, fps in sorted(conflicts.items())],
    }


# --------------------------------------------------------------------------- 渲染


def format_text(lineage: Lineage) -> str:
    """终端查看用：先给总量，再给两个缺口明细。"""
    stats = lineage.stats
    if not lineage.nodes:
        return "没有找到任何血缘产物（确认 --outputs 指向运行输出目录）"
    lines = [f"血缘图：{stats['nodes']} 个节点 / {stats['edges']} 条边"]
    if stats["by_kind"]:
        parts = [f"{KIND_LABELS.get(k, k)} {v}" for k, v in stats["by_kind"].items()]
        lines.append("  节点   " + "  ".join(parts))
    if stats["by_relation"]:
        parts = [f"{k} {v}" for k, v in stats["by_relation"].items()]
        lines.append("  关系   " + "  ".join(parts))
    lines.append(f"断链   {stats['dangling']} 个节点指向的路径已不存在")
    for item in stats["dangling_nodes"]:
        lines.append(f"  - {KIND_LABELS.get(item['kind'], item['kind'])} {item['label']}  {item['path']}")
    lines.append(f"孤立   {stats['orphan_artifacts']} 个产物没有上游运行记录")
    for item in stats["orphan_nodes"]:
        lines.append(f"  - {KIND_LABELS.get(item['kind'], item['kind'])} {item['label']}")
    if stats.get("dataset_identity_conflicts"):
        lines.append(f"身份   {stats['dataset_identity_conflicts']} 个数据集路径在不同运行里"
                     "内容不同（已按内容拆成多个节点）")
        for item in stats["dataset_conflicts"]:
            lines.append(f"  - {item['path']}  指纹 {', '.join(item['fingerprints'])}")
    return "\n".join(lines)


#: 每种节点用不同的形状，让图上的「层」一眼可辨（mermaid 形状语法）
_SHAPES: dict[str, tuple[str, str]] = {
    "batch": ("[[", "]]"),      # 子程序框：一批数据
    "dataset": ("[(", ")]"),    # 圆柱：数据
    "run": ("(", ")"),          # 圆角：计算
    "report": ("[", "]"),
    "review": ("[", "]"),
    "cleaned": ("[", "]"),
    "version": ("{{", "}}"),    # 六边形：不可变快照
    "round": ("([", "])"),      # 体育场形：轮次
}

#: 形状不够用时靠颜色区分「数据 / 计算 / 产物 / 快照」
_CLASS_OF_KIND: dict[str, str] = {
    "batch": "batch",
    "dataset": "dataset",
    "run": "run",
    "report": "artifact",
    "review": "artifact",
    "cleaned": "artifact",
    "version": "version",
    "round": "round",
}

_CLASS_DEFS = [
    "classDef dataset fill:#eaf5ef,stroke:#79a891,color:#12312a",
    "classDef batch fill:#f0f0f2,stroke:#b9b9c0,color:#2a2a33",
    "classDef run fill:#eef2f8,stroke:#93a7c2,color:#1b2733",
    "classDef artifact fill:#f7f7f8,stroke:#c3c3ca,color:#2a2a33",
    "classDef version fill:#fbf4e6,stroke:#c9a86a,color:#3a2f18",
    "classDef round fill:#f3effa,stroke:#a996cc,color:#2b2138",
]


def _mermaid_text(text: Any, limit: int = 42) -> str:
    """mermaid 标签只能用双引号包裹，内部引号与尖括号必须清掉，否则图直接坏。"""
    raw = str(text).replace('"', "'").replace("<", "‹").replace(">", "›")
    raw = " ".join(raw.split())
    return raw if len(raw) <= limit else raw[: limit - 1] + "…"


def to_mermaid(lineage: Lineage, *, max_nodes: int = 80) -> str:
    """渲染成 mermaid flowchart。节点过多时按度数保留主干，并显式标注截断。"""
    if not lineage.nodes:
        return "flowchart LR\n  empty[\"没有找到血缘产物\"]"

    nodes = lineage.nodes
    truncated = False
    if len(nodes) > max_nodes:
        # 度数高的节点是链路的骨架（数据集、运行、被反复引用的报告），先保它们
        degree: Counter[str] = Counter()
        for edge in lineage.edges:
            degree[edge["src"]] += 1
            degree[edge["dst"]] += 1
        keep = {node["node_id"] for node in sorted(
            nodes, key=lambda n: (-degree[n["node_id"]], KIND_ORDER.get(n["kind"], 99),
                                  n["label"]))[:max_nodes]}
        truncated = True
        nodes = [node for node in nodes if node["node_id"] in keep]

    alias = {node["node_id"]: f"n{index}" for index, node in enumerate(nodes)}
    lines = ["flowchart LR"]
    if truncated:
        lines.append(f"  %% 已截断：仅保留度数最高的 {max_nodes}/{len(lineage.nodes)} 个节点，"
                     "加 --max-nodes 可放宽")

    classes: dict[str, list[str]] = {}
    for node in nodes:
        open_shape, close_shape = _SHAPES.get(node["kind"], ("[", "]"))
        text = _mermaid_text(node["label"])
        lines.append(f'  {alias[node["node_id"]]}{open_shape}"{text}"{close_shape}')
        classes.setdefault(_CLASS_OF_KIND.get(node["kind"], "artifact"), []).append(
            alias[node["node_id"]])

    for edge in lineage.edges:
        src, dst = alias.get(edge["src"]), alias.get(edge["dst"])
        if not src or not dst:
            continue  # 截断后两端不都在图里
        lines.append(f'  {src} -->|{_mermaid_text(edge["relation"], 8)}| {dst}')

    lines.extend(f"  {definition}" for definition in _CLASS_DEFS)
    for name, members in sorted(classes.items()):
        lines.append(f"  class {','.join(members)} {name}")
    return "\n".join(lines)


def render(lineage: Lineage, fmt: str = "text", *, max_nodes: int = 80) -> str:
    if fmt == "mermaid":
        return to_mermaid(lineage, max_nodes=max_nodes)
    if fmt == "json":
        return json.dumps(lineage.to_dict(), ensure_ascii=False, indent=2)
    return format_text(lineage)


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lerobot-data-quality-lineage",
        description="从运行产物还原数据血缘（节点表 + 边表），可输出 mermaid / json / 文本",
    )
    parser.add_argument("--outputs", nargs="+", default=["outputs"],
                        help="运行输出目录（可多个，递归查找 run_summary / 报告 / ledger）")
    parser.add_argument("--dataset", nargs="*", default=None,
                        help="数据集目录（额外读取其 .lrdq 版本库）")
    parser.add_argument("--format", choices=("text", "mermaid", "json"), default="text",
                        help="输出格式（默认 text，给终端看）")
    parser.add_argument("--max-nodes", type=int, default=80,
                        help="mermaid 最多画多少个节点，超出按度数保留主干")
    parser.add_argument("--out", default=None, help="写入文件（默认打印到 stdout）")
    parser.add_argument("--verbose", "-v", action="store_true", help="输出 DEBUG 日志")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")
    lineage = build(args.outputs, datasets=args.dataset)
    if not lineage.nodes:
        print("没有找到任何血缘产物（确认 --outputs 指向运行输出目录）")
        return 1

    output = render(lineage, args.format, max_nodes=args.max_nodes)
    if args.out:
        destination = Path(args.out).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(output + "\n", encoding="utf-8")
        print(f"已写入 {destination}（{lineage.stats['nodes']} 个节点 / "
              f"{lineage.stats['edges']} 条边）")
    else:
        print(output)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    sys.exit(main())
