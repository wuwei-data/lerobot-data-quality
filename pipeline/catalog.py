# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""元数据检索：把运行产物注册成 SQL 视图，并把状态固化进表（DuckDB）。

本项目的元数据本来就是「一堆文件」：每份 review_queue.csv、每份
quality_report.json、ingest_ledger.jsonl，加上数据集自己的 parquet 分片。
DuckDB 可以直接原地读这些格式，不需要 ETL、不需要起服务，于是「跨运行、
跨数据集」的检索就是一条 SQL：

    lerobot-data-quality-catalog --outputs outputs --dataset data/gym_xarm_pointcloud \\
        --sql "select filename, count(*) from reviews
               where coalesce(reviewer_disposition, '') <> '' group by 1"

视图（有文件才建，全部是 DuckDB view：不复制、不修改产物）：

    reviews <- **/review_queue*.csv（自动识别列名，多运行并集）
    reports <- **/quality_report*.json
    ledger  <- **/*ledger*.jsonl
    frames  <- <dataset>/**/*.parquet（惰性扫描，用到哪列选哪列）
    lineage_nodes / lineage_edges <- 由 pipeline.lineage 从上述产物推导出的血缘图

血缘与前三者不同：它没有对应的文件，是从产物关系推导出来的，所以用 Arrow 表
挂在连接上。对调用方没有区别，仍然是一条 SQL 就能 join。

视图只解决「怎么查」，不解决「记着」——视图随进程消失、每次都要重新扫盘。
需要状态时用 ``--record`` 把 runs / versions / 血缘固化成表（见 pipeline.metadata），
同一个 ``--db`` 文件既是视图的宿主也是元数据的载体：``--sql`` 可以 join 两者。

duckdb 是可选依赖（pip install lerobot-data-quality[catalog]），不装不影响主链路。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

LOG = logging.getLogger(__name__)

# 视图名 -> (文件模式, DuckDB 读取函数)
ARTIFACTS: dict[str, tuple[str, str]] = {
    "reviews": ("**/review_queue*.csv", "read_csv"),
    "reports": ("**/quality_report*.json", "read_json"),
    "ledger": ("**/*ledger*.jsonl", "read_json"),
}


def _import_duckdb() -> Any:
    try:
        import duckdb
    except ImportError:  # pragma: no cover - 可选依赖缺失时的可读提示
        raise SystemExit(
            "需要 duckdb（可选依赖）：pip install 'lerobot-data-quality[catalog]'"
        ) from None
    return duckdb


def connect(
    outputs: str | Path | Iterable[str | Path],
    *,
    dataset: str | Path | None = None,
    database: str | Path | None = None,
) -> Any:
    """建立（默认内存）连接并按产物注册只读视图，返回连接对象。"""
    duckdb = _import_duckdb()
    conn = duckdb.connect(str(database) if database else ":memory:")
    register(conn, outputs, dataset=dataset)
    return conn


def register(
    conn: Any,
    outputs: str | Path | Iterable[str | Path],
    *,
    dataset: str | Path | None = None,
) -> list[str]:
    """按实际存在的文件建视图，返回建成功的视图名（按注册顺序）。"""
    roots = [Path(p).expanduser() for p in _as_list(outputs)]
    created: list[str] = []
    for view, (pattern, reader) in ARTIFACTS.items():
        files = sorted(
            str(path) for root in roots if root.is_dir() for path in root.glob(pattern)
        )
        if not files:
            continue
        conn.execute(
            f"create or replace view {view} as select * from {reader}"
            f"({_sql_paths(files)}, auto_detect=true, union_by_name=true, filename=true)"
        )
        created.append(view)
        LOG.info("catalog 视图 %s：%d 个文件", view, len(files))

    if dataset is not None:
        root = Path(dataset).expanduser()
        if any(root.glob("**/*.parquet")):
            conn.execute(
                "create or replace view frames as select * from read_parquet"
                f"({_sql_paths([str(root / '**' / '*.parquet')])}, union_by_name=true, filename=true)"
            )
            created.append("frames")

    created.extend(_register_lineage(conn, roots, dataset))
    return created


def _register_lineage(conn: Any, roots: list[Path],
                      dataset: str | Path | None = None) -> list[str]:
    """把血缘图挂成 lineage_nodes / lineage_edges 两个视图。

    节点和边都是从产物推导出来的，没有对应文件，所以走 Arrow 表注册。
    attrs 是多层字典、每类节点字段还不一样，压平成 JSON 字符串，检索时用
    `json_extract_string(attrs_json, '$.status')` 取；固定列单独留出来给过滤用。
    """
    from pipeline import lineage as lineage_mod  # 延迟导入：避免 catalog 与 lineage 循环依赖

    try:
        import pyarrow as pa
    except ImportError:  # pragma: no cover - pyarrow 是主依赖，缺失说明环境不完整
        LOG.warning("没有 pyarrow，跳过血缘视图")
        return []

    graph = lineage_mod.build(roots, datasets=[dataset] if dataset else None)
    if not graph.nodes:
        return []

    node_schema = pa.schema([
        ("node_id", pa.string()), ("kind", pa.string()), ("kind_label", pa.string()),
        ("label", pa.string()), ("path", pa.string()), ("exists", pa.bool_()),
        ("attrs_json", pa.string()),
    ])
    node_rows = [
        {
            "node_id": node["node_id"], "kind": node["kind"],
            "kind_label": node["kind_label"], "label": node["label"],
            "path": node["path"], "exists": node["exists"],
            "attrs_json": json.dumps(node.get("attrs") or {}, ensure_ascii=False, default=str),
        }
        for node in graph.nodes
    ]

    kinds = {node["node_id"]: node["kind"] for node in graph.nodes}
    edge_schema = pa.schema([
        ("src", pa.string()), ("dst", pa.string()), ("relation", pa.string()),
        ("src_kind", pa.string()), ("dst_kind", pa.string()),
    ])
    edge_rows = [
        {"src": edge["src"], "dst": edge["dst"], "relation": edge["relation"],
         "src_kind": kinds.get(edge["src"]), "dst_kind": kinds.get(edge["dst"])}
        for edge in graph.edges
    ]

    # from_pylist 空列表推不出 schema，所以显式给 schema，空图也能建出空视图
    conn.register("lineage_nodes", pa.Table.from_pylist(node_rows, schema=node_schema))
    conn.register("lineage_edges", pa.Table.from_pylist(edge_rows, schema=edge_schema))
    LOG.info("catalog 视图 lineage_nodes：%d 个节点 / %d 条边",
             len(node_rows), len(edge_rows))
    return ["lineage_nodes", "lineage_edges"]


def _sql_paths(paths: list[str]) -> str:
    """把文件列表渲染成 SQL 字面量（CREATE VIEW 不支持 prepared 参数）。"""
    return "[" + ", ".join("'" + str(p).replace("'", "''") + "'" for p in paths) + "]"


def run(conn: Any, sql: str) -> Any:
    """执行一条 SQL 并返回 DuckDB 关系（调用方决定 show / df / fetch）。"""
    return conn.sql(sql)


def _as_list(value: str | Path | Iterable[str | Path]) -> list[str | Path]:
    if isinstance(value, (str, Path)):
        return [value]
    return list(value)


def _describe(conn: Any, views: list[str]) -> str:
    lines = []
    for view in views:
        rows = conn.execute(f"select count(*) from {view}").fetchall()
        lines.append(f"  {view:<8} {rows[0][0]:>8} 行")
    return "\n".join(lines) or "  （没有找到可注册的产物：确认 --outputs 指向运行输出目录）"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lerobot-data-quality-catalog",
        description="把运行产物注册成 SQL 视图（只读），用于跨运行/跨数据集检索",
    )
    parser.add_argument("--outputs", nargs="+", default=["outputs"],
                        help="运行输出目录（可多个，递归查找 review_queue / quality_report / ledger）")
    parser.add_argument("--dataset", help="数据集根目录：额外注册 frames 视图（惰性扫描 parquet）")
    parser.add_argument("--db", help="持久化到 duckdb 文件（默认内存库，退出即弃）")
    parser.add_argument("--record", nargs="+", metavar="DIR",
                        help="把运行产物固化进元数据表（runs / versions / 血缘），可重复执行；需配合 --db")
    parser.add_argument("--versions", metavar="DATASET",
                        help="同时固化该数据集的版本快照（<dataset>/.lrdq/versions/*.json）")
    parser.add_argument("--sql", help="执行一条 SQL 并打印结果")
    parser.add_argument("--list", action="store_true", help="只列出视图与行数")
    parser.add_argument("--verbose", "-v", action="store_true", help="输出 DEBUG 日志")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")
    if args.record or args.versions:
        if not args.db:
            print("--record / --versions 需要 --db 指向一个文件（内存库退出即弃）")
            return 2
        # 先落表再建视图：同一个 duckdb 文件里，表由另一个连接创建，
        # 后开的连接才看得到；反过来会读到旧目录快照而报「表不存在」
        _record(args)
        print()
    conn = connect(args.outputs, dataset=args.dataset, database=args.db)
    views = [name for name in (*ARTIFACTS, "frames", "lineage_nodes", "lineage_edges")
             if _has_view(conn, name)]
    print("可用视图：")
    print(_describe(conn, views))
    if args.sql:
        print()
        conn.sql(args.sql).show()
    return 0


def _record(args: argparse.Namespace) -> None:
    """把磁盘产物固化进元数据表，打印本次写入的量。"""
    from pipeline import metadata  # 延迟导入：不用 --record 时不碰元数据层

    recorded = 0
    with metadata.MetadataStore(args.db) as store:
        for root in args.record or []:
            for run_dir in metadata.discover_runs(root):
                if metadata.record_run(store, run_dir, dataset=args.dataset) is not None:
                    recorded += 1
        versions = metadata.record_versions(store, args.versions) if args.versions else 0
        counts = store.counts()
    print(f"已固化 {recorded} 个运行、{versions} 个版本快照 -> {args.db}")
    print("  " + "  ".join(f"{name} {rows} 行" for name, rows in counts.items()))


def _has_view(conn: Any, name: str) -> bool:
    rows = conn.execute(
        "select count(*) from duckdb_views() where view_name = ? and not internal", [name]
    ).fetchall()
    return bool(rows and rows[0][0])


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    sys.exit(main())
