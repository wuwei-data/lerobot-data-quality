# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""可写元数据表：把「一堆文件」升级成一份带状态的事实源。

``pipeline.catalog`` 解决的是「怎么用一条 SQL 检索产物」，但它建的是**视图**：
每次查询都要重新扫盘，进程退出即消失。视图回答不了平台最先要回答的两个问题——
这个数据集现在的最新版本是哪一版？这份产物的血缘来自哪次运行？没有状态就没有答案。

这里用同一个 DuckDB 文件同时承担索引与状态，四张表：

    runs           运行事实（状态、退出码、episode/帧数、健康等级、处置分布）
    versions       版本快照事实（父版本、tree_digest、文件数、字节数）
    lineage_nodes  按 run 归档的血缘节点
    lineage_edges  按 run 归档的血缘边

三条设计取舍：

* **事实仍在文件里，表只是索引**：删掉库不会丢任何数据，重跑 ``--record`` 即可重建。
  这也解释了为什么不做「先写库再写盘」——磁盘产物才是不可替代的那份。
* **主键幂等**：同一个 run 重录只更新不新增；血缘按 run 整体替换，节点消失后不留残影。
  增量重跑（--incremental）会反复触碰同一个 output_dir，幂等是能不能天天跑的前提。
* **不往主链路里塞隐式写库**：元数据落表失败不应该改变数据流程的退出码，落表统一交给
  CLI（cron / CI 里多一条命令）。DuckDB 同一时刻只允许一个写连接，批量记录一次事务写完。

duckdb 是可选依赖（``pip install 'lerobot-data-quality[catalog]'``），不装不影响主链路。
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

LOG = logging.getLogger(__name__)

#: 默认元数据库文件名（放在输出根目录下，与各 run 目录平级）
DEFAULT_DB_NAME = "metadata.duckdb"

#: 一个「运行目录」的两种标识文件，有其一即可识别
RUN_SUMMARY = "run_summary.json"
QUALITY_REPORT = "quality_report.json"

# 列定义集中在一处：建表与 upsert 都从这里推，避免两边漂移
RUN_COLUMNS: tuple[str, ...] = (
    "run_id", "dataset_path", "output_dir", "mode", "started_at", "status", "exit_code",
    "episodes", "frames", "health_level", "valid_episodes", "invalid_episodes",
    "valid_ratio", "remaining_episodes", "remaining_frames", "disposition_json",
    "report_path", "updated_at",
)
VERSION_COLUMNS: tuple[str, ...] = (
    "version_id", "dataset_path", "parent", "created_at", "note", "tree_digest",
    "num_files", "bytes", "recorded_at",
)
NODE_COLUMNS: tuple[str, ...] = (
    "run_id", "node_id", "kind", "kind_label", "label", "path", "exists", "attrs_json",
)
EDGE_COLUMNS: tuple[str, ...] = ("run_id", "src", "dst", "relation")

#: 表 -> 主键列（upsert 的冲突目标）
PRIMARY_KEYS: dict[str, tuple[str, ...]] = {
    "runs": ("run_id",),
    "versions": ("version_id",),
    "lineage_nodes": ("run_id", "node_id"),
    "lineage_edges": ("run_id", "src", "dst", "relation"),
}

_SCHEMA: tuple[str, ...] = (
    """
    create table if not exists runs (
        run_id             varchar primary key,
        dataset_path       varchar,
        output_dir         varchar,
        mode               varchar,
        started_at         varchar,
        status             varchar,
        exit_code          integer,
        episodes           bigint,
        frames             bigint,
        health_level       varchar,
        valid_episodes     bigint,
        invalid_episodes   bigint,
        valid_ratio        double,
        remaining_episodes bigint,
        remaining_frames   bigint,
        disposition_json   varchar,
        report_path        varchar,
        updated_at         varchar
    )
    """,
    """
    create table if not exists versions (
        version_id   varchar primary key,
        dataset_path varchar,
        parent       varchar,
        created_at   varchar,
        note         varchar,
        tree_digest  varchar,
        num_files    integer,
        bytes        bigint,
        recorded_at  varchar
    )
    """,
    """
    create table if not exists lineage_nodes (
        run_id     varchar,
        node_id    varchar,
        kind       varchar,
        kind_label varchar,
        label      varchar,
        path       varchar,
        "exists"   boolean,
        attrs_json varchar,
        primary key (run_id, node_id)
    )
    """,
    """
    create table if not exists lineage_edges (
        run_id   varchar,
        src      varchar,
        dst      varchar,
        relation varchar,
        primary key (run_id, src, dst, relation)
    )
    """,
)


def _import_duckdb() -> Any:
    try:
        import duckdb
    except ImportError:  # pragma: no cover - 可选依赖缺失时的可读提示
        raise SystemExit(
            "需要 duckdb（可选依赖）：pip install 'lerobot-data-quality[catalog]'"
        ) from None
    return duckdb


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _read_json(path: Path) -> dict[str, Any]:
    """读 JSON；文件缺失或损坏都返回空字典——索引缺一列不该阻断整批记录。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _upsert_sql(table: str, columns: tuple[str, ...]) -> str:
    """按主键生成 upsert 语句：存在则整行更新，不存在则插入。

    没有非主键列时（如 lineage_edges 四列全在主键里）退化成 do nothing——
    重复写入同一行本来就无副作用。
    """
    keys = PRIMARY_KEYS[table]
    placeholders = ", ".join("?" for _ in columns)
    updates = ", ".join(f"{col} = excluded.{col}" for col in columns if col not in keys)
    conflict = ", ".join(keys)
    action = f"do update set {updates}" if updates else "do nothing"
    return (
        f"insert into {table} ({', '.join(columns)}) values ({placeholders}) "
        f"on conflict ({conflict}) {action}"
    )


class MetadataStore:
    """一个 DuckDB 文件上的元数据库；全部写入走 upsert，可反复执行。"""

    def __init__(self, path: str | Path = DEFAULT_DB_NAME, *, read_only: bool = False) -> None:
        self.path = Path(path).expanduser()
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = _import_duckdb().connect(str(self.path), read_only=read_only)
        if not read_only:
            self._init_schema()

    # -- 生命周期 ---------------------------------------------------------
    def _init_schema(self) -> None:
        for statement in _SCHEMA:
            self._conn.execute(statement)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "MetadataStore":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # -- 写入 -------------------------------------------------------------
    def upsert_run(self, row: dict[str, Any]) -> str:
        values = [row.get(col) for col in RUN_COLUMNS]
        values[RUN_COLUMNS.index("updated_at")] = row.get("updated_at") or _now()
        self._conn.execute(_upsert_sql("runs", RUN_COLUMNS), values)
        return str(row.get("run_id"))

    def upsert_version(self, row: dict[str, Any]) -> str:
        values = [row.get(col) for col in VERSION_COLUMNS]
        values[VERSION_COLUMNS.index("recorded_at")] = row.get("recorded_at") or _now()
        self._conn.execute(_upsert_sql("versions", VERSION_COLUMNS), values)
        return str(row.get("version_id"))

    def replace_lineage(
        self, run_id: str, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]
    ) -> tuple[int, int]:
        """整体替换某次运行的血缘。

        只做 upsert 不够：重跑后消失的节点会以旧行留在表里，血缘图就会长出
        已经不存在的产物。因此按 run 先删后插，且放在同一个事务里。
        """
        self._conn.execute("begin")
        try:
            self._conn.execute("delete from lineage_nodes where run_id = ?", [run_id])
            self._conn.execute("delete from lineage_edges where run_id = ?", [run_id])
            if nodes:
                self._conn.executemany(
                    _upsert_sql("lineage_nodes", NODE_COLUMNS),
                    [[run_id, *[node.get(col) for col in NODE_COLUMNS[1:]]] for node in nodes],
                )
            if edges:
                self._conn.executemany(
                    _upsert_sql("lineage_edges", EDGE_COLUMNS),
                    [[run_id, *[edge.get(col) for col in EDGE_COLUMNS[1:]]] for edge in edges],
                )
            self._conn.execute("commit")
        except Exception:
            self._conn.execute("rollback")
            raise
        return len(nodes), len(edges)

    # -- 读取 -------------------------------------------------------------
    def query(self, sql: str) -> Any:
        """执行 SQL 并返回可 fetch 的连接（已物化结果，不是惰性 relation）。"""
        return self._conn.execute(sql)

    def counts(self) -> dict[str, int]:
        return {
            table: int(self._conn.execute(f"select count(*) from {table}").fetchone()[0])
            for table in PRIMARY_KEYS
        }

    def latest_version(self, dataset_path: str | Path) -> str | None:
        """该数据集最新一次快照的 version_id（created_at 相同则按 id 兜底排序）。"""
        row = self._conn.execute(
            "select version_id from versions where dataset_path = ?"
            " order by created_at desc, version_id desc limit 1",
            [str(Path(dataset_path).expanduser().resolve())],
        ).fetchone()
        return row[0] if row else None


# -- 从磁盘产物记录 ------------------------------------------------------


def discover_runs(root: str | Path) -> list[Path]:
    """在目录树里找出所有「运行目录」（含 run_summary / quality_report 的父目录）。

    递归找而不是只看一层：历史产物有 outputs/<run>/ 也有 outputs/badcase_audit/<case>/。
    清洗结果目录不写这两个文件，所以不会误命中。
    """
    base = Path(root).expanduser()
    if not base.is_dir():
        return [base] if base.is_file() else []
    found = {path.parent.resolve() for name in (RUN_SUMMARY, QUALITY_REPORT)
             for path in base.rglob(name)}
    return sorted(found)


def run_id_of(run_dir: Path) -> str:
    """运行标识：优先用 run_summary 里写的 run_id，否则按路径哈希造一个稳定值。

    必须稳定，否则同一个目录重录会变成两行，幂等就失效了。
    """
    summary = _read_json(run_dir / RUN_SUMMARY)
    if summary.get("run_id"):
        return str(summary["run_id"])
    digest = hashlib.sha1(str(run_dir.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{run_dir.name}-{digest}"


def record_run(
    store: MetadataStore, run_dir: str | Path, *, dataset: str | Path | None = None
) -> dict[str, Any] | None:
    """把一个运行目录的事实与血缘写进元数据库；无产物可识别时返回 None。"""
    root = Path(run_dir).expanduser()
    summary = _read_json(root / RUN_SUMMARY)
    report = _read_json(root / QUALITY_REPORT)
    if not summary and not report:
        LOG.warning("跳过 %s：没有 %s 或 %s", root, RUN_SUMMARY, QUALITY_REPORT)
        return None

    block = report.get("summary") or {}
    run_id = run_id_of(root)
    dataset_path = str(dataset) if dataset else summary.get("dataset_path")
    row: dict[str, Any] = {
        "run_id": run_id,
        "dataset_path": str(Path(dataset_path).expanduser()) if dataset_path else None,
        "output_dir": summary.get("output_dir") or str(root.resolve()),
        "mode": summary.get("mode"),
        "started_at": summary.get("started_at"),
        # 没有 run_summary 的历史产物只能标 unknown，不能假装成功
        "status": summary.get("status") or "unknown",
        "exit_code": summary.get("exit_code"),
        "episodes": summary.get("episodes") if summary.get("episodes") is not None
        else block.get("total_episodes"),
        "frames": summary.get("frames"),
        "health_level": block.get("health_level"),
        "valid_episodes": block.get("valid_episodes"),
        "invalid_episodes": block.get("invalid_episodes"),
        "valid_ratio": block.get("valid_ratio"),
        "remaining_episodes": block.get("remaining_episodes"),
        "remaining_frames": block.get("remaining_frames"),
        "disposition_json": json.dumps(block.get("disposition") or {}, ensure_ascii=False),
        "report_path": str(root / QUALITY_REPORT) if (root / QUALITY_REPORT).is_file() else None,
        "updated_at": _now(),
    }
    store.upsert_run(row)

    nodes, edges = _lineage_of(root, row["dataset_path"])
    store.replace_lineage(run_id, nodes, edges)
    LOG.info("记录 run %s：%d 个血缘节点 / %d 条边", run_id, len(nodes), len(edges))
    return {**row, "lineage_nodes": len(nodes), "lineage_edges": len(edges)}


def _lineage_of(root: Path, dataset_path: str | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """复用 lineage 推导，转成表行；血缘本身没有文件，只能从产物关系现算。"""
    from pipeline import lineage as lineage_mod  # 延迟导入：避免只查表时也拉起血缘

    graph = lineage_mod.build([root], datasets=[dataset_path] if dataset_path else None)
    nodes = [
        {
            "node_id": node["node_id"],
            "kind": node["kind"],
            "kind_label": node["kind_label"],
            "label": node["label"],
            "path": node["path"],
            "exists": bool(node["exists"]),
            "attrs_json": json.dumps(node.get("attrs") or {}, ensure_ascii=False, default=str),
        }
        for node in graph.nodes
    ]
    edges = [
        {"src": edge["src"], "dst": edge["dst"], "relation": edge["relation"]}
        for edge in graph.edges
    ]
    return nodes, edges


def record_versions(
    store: MetadataStore, dataset_root: str | Path, *, store_dir: str | Path | None = None
) -> int:
    """把某个数据集的版本快照记录进表，返回写入条数。

    读的是 versions.py 落盘的 ``<store>/versions/*.json``——快照文件仍是事实，
    这里只是给它建索引，所以不会去实例化 DatasetVersionStore（那会建目录、有副作用）。
    """
    from pipeline import versions as versions_mod

    root = Path(dataset_root).expanduser().resolve()
    base = Path(store_dir).expanduser() if store_dir else root / versions_mod.STORE_DIR
    versions_dir = base / "versions"
    if not versions_dir.is_dir():
        LOG.info("没有版本快照目录，跳过：%s", versions_dir)
        return 0

    written = 0
    for path in sorted(versions_dir.glob("*.json")):
        record = _read_json(path)
        if not record.get("version_id"):
            continue
        files = record.get("files") or {}
        store.upsert_version({
            "version_id": record["version_id"],
            "dataset_path": str(root),
            "parent": record.get("parent"),
            "created_at": record.get("created_at"),
            "note": record.get("note"),
            "tree_digest": record.get("tree_digest"),
            "num_files": len(files),
            "bytes": sum(int(item.get("size") or 0) for item in files.values()),
            "recorded_at": _now(),
        })
        written += 1
    LOG.info("记录 %d 个版本快照：%s", written, root)
    return written
