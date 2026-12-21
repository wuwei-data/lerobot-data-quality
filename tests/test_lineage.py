# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""数据血缘（pipeline.lineage）的单测。

策略：不跑真实流水线，直接按产物格式在 tmp_path 里造文件，验证五件事——
节点按路径去重、边的方向正确、ledger 与 run_summary 复用同一个运行节点、
断链与孤立产物能被计数、mermaid 渲染出来的语法不会坏。
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from pipeline.lineage import build, format_text, render, to_mermaid


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _fixture(tmp_path: Path, *, dataset_exists: bool = True) -> dict[str, Path]:
    """造一套最小但字段齐全的产物：数据集 + 版本库 + 一次运行 + 一个回流批次。"""
    dataset = tmp_path / "data" / "gym"
    dataset.mkdir(parents=True)
    _write_json(dataset / "meta" / "info.json", {"codebase_version": "v3.0"})

    versions = dataset / ".lrdq" / "versions"
    _write_json(versions / "v1.json", {
        "version_id": "v1", "parent": None, "note": "采集基线",
        "created_at": "2026-12-01T00:00:00+00:00",
        "tree_digest": "a" * 40, "file_count": 2, "total_bytes": 100,
    })
    _write_json(versions / "v2.json", {
        "version_id": "v2", "parent": "v1", "note": "清洗后",
        "created_at": "2026-12-02T00:00:00+00:00",
        "tree_digest": "b" * 40, "file_count": 2, "total_bytes": 90,
        "params": {"scale_policy": "repair"},
    })

    run_dir = tmp_path / "outputs" / "run1"
    cleaned = run_dir / "cleaned_dataset"
    cleaned.mkdir(parents=True)
    report = run_dir / "quality_report.json"
    queue = run_dir / "review_queue.csv"
    _write_json(report, {
        "schema_version": 2,
        "generated_at": "2026-12-15T12:00:00+08:00",
        "dataset": {"path": str(dataset), "name": "gym",
                    "codebase_version": "v3.0", "fingerprint": "fp-dataset"},
        "summary": {"total_episodes": 2, "total_frames": 80,
                    "disposition": {"keep": 1, "repair": 0, "review": 1, "drop": 0},
                    "health_level": "注意"},
    })
    queue.write_text("episode_index,reviewer_disposition\n", encoding="utf-8")
    _write_json(run_dir / "run_summary.json", {
        "run_id": "20261215-120000-1",
        "started_at": "2026-12-15T12:00:00+08:00",
        "dataset_path": str(dataset),
        "output_dir": str(run_dir),
        "config_file": None,
        "mode": "full",
        "episodes": 2,
        "frames": 80,
        "reports": {
            "quality_report": str(report),
            "review_queue": str(queue),
            "cleaned_dataset": str(cleaned),
            "plots": str(run_dir / "plots"),  # 目录产物，不应进图
        },
        "status": "ok",
        "exit_code": 0,
        "elapsed_sec": 3.2,
    })

    work = tmp_path / "ingest_work"
    ledger = work / "ingest_ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    base = {
        "schema_version": 1, "fingerprint": "fp-batch", "batch": "dance_r1_a",
        "dataset_path": str(dataset), "output_dir": str(run_dir),
        "report": str(report), "review_queue": str(queue),
        "episodes": 2, "frames": 80,
        "flywheel": {"round": "r1", "policy_version": "v3", "collection_mode": "teleop"},
        "updated_at": "2026-12-15T12:00:00+08:00",
    }
    # append-only 语义：同一指纹两行，最后写入者胜出
    rows = [dict(base, status="needs_review"), dict(base, status="accepted")]
    ledger.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                      encoding="utf-8")
    _write_json(work / "flywheel_report.json", {
        "round": "r1", "policy_versions": ["v3"], "batches": 1,
        "episodes": 2, "frames": 80, "generated_at": "2026-12-15T12:05:00+08:00",
    })
    if not dataset_exists:
        # 断链场景：产物记录里还指向这个路径，但目录已经被搬走
        shutil.rmtree(dataset)
    return {"dataset": dataset, "run_dir": run_dir, "work": work,
            "report": report, "queue": queue, "cleaned": cleaned}


def _build(tmp_path: Path, fixture: dict[str, Path]):
    """按真实用法传两个根：运行输出目录 + ingest 工作目录。"""
    return build([tmp_path / "outputs", fixture["work"]], datasets=[fixture["dataset"]])


def _one(graph, kind: str, label: str) -> dict[str, Any]:
    """按类型+标签取唯一节点；取不到或取到多个都算测试失败。"""
    matches = [n for n in graph.nodes if n["kind"] == kind and n["label"] == label]
    assert len(matches) == 1, f"{kind}/{label} 期望 1 个节点，实际 {len(matches)} 个"
    return matches[0]


def _pairs(graph, relation: str) -> set[tuple[str, str]]:
    return {(e["src"], e["dst"]) for e in graph.edges if e["relation"] == relation}


def _kinds(graph) -> dict[str, int]:
    counts: dict[str, int] = {}
    for node in graph.nodes:
        counts[node["kind"]] = counts.get(node["kind"], 0) + 1
    return counts


# --------------------------------------------------------------------------- 图结构


def test_build_links_full_chain(tmp_path):
    fixture = _fixture(tmp_path)
    graph = _build(tmp_path, fixture)

    dataset = _one(graph, "dataset", "gym")
    run = _one(graph, "run", "run1")
    report = _one(graph, "report", "quality_report.json")
    review = _one(graph, "review", "review_queue.csv")
    cleaned = _one(graph, "cleaned", "cleaned_dataset")
    batch = _one(graph, "batch", "dance_r1_a")
    round_node = _one(graph, "round", "r1")

    # 数据集被这次运行质检，运行产出三个产物
    assert (dataset["node_id"], run["node_id"]) in _pairs(graph, "质检")
    assert (run["node_id"], report["node_id"]) in _pairs(graph, "产出")
    assert (run["node_id"], review["node_id"]) in _pairs(graph, "产出")
    assert (run["node_id"], cleaned["node_id"]) in _pairs(graph, "产出")
    # 采集批次接入数据集、触发运行，并归属到轮次
    assert (batch["node_id"], dataset["node_id"]) in _pairs(graph, "接入")
    assert (batch["node_id"], run["node_id"]) in _pairs(graph, "触发")
    assert (round_node["node_id"], batch["node_id"]) in _pairs(graph, "包含")

    # plots 是目录，不是数据链路上的一环
    assert not any(node["label"] == "plots" for node in graph.nodes)
    assert graph.stats["dangling"] == 0
    assert graph.stats["orphan_artifacts"] == 0


def test_run_node_is_deduped_across_ledger_and_summary(tmp_path):
    """ledger 只有 output_dir，run_summary 只有 run_id，两者必须落到同一个节点。"""
    fixture = _fixture(tmp_path)
    graph = _build(tmp_path, fixture)
    assert _kinds(graph)["run"] == 1
    # ledger 写入的状态被合并进同一个运行节点的属性里
    assert _one(graph, "run", "run1")["attrs"]["mode"] == "full"


def test_artifact_nodes_are_deduped_by_path(tmp_path):
    """同一份报告被 run_summary 和 glob 各扫到一次，图上只能出现一个节点。"""
    fixture = _fixture(tmp_path)
    graph = _build(tmp_path, fixture)
    assert _kinds(graph)["report"] == 1
    # 没有产出三角形：数据集只连到运行，不直接连报告
    dataset = _one(graph, "dataset", "gym")
    report = _one(graph, "report", "quality_report.json")
    assert (dataset["node_id"], report["node_id"]) not in _pairs(graph, "质检结果")


def test_ledger_keeps_latest_record_per_fingerprint(tmp_path):
    fixture = _fixture(tmp_path)
    graph = _build(tmp_path, fixture)
    batch = _one(graph, "batch", "dance_r1_a")
    assert batch["attrs"]["status"] == "accepted"


def test_version_chain_links_dataset_and_parent(tmp_path):
    fixture = _fixture(tmp_path)
    graph = _build(tmp_path, fixture)
    v1 = _one(graph, "version", "v1")
    v2 = _one(graph, "version", "v2")
    dataset = _one(graph, "dataset", "gym")

    assert (dataset["node_id"], v1["node_id"]) in _pairs(graph, "快照")
    assert (dataset["node_id"], v2["node_id"]) in _pairs(graph, "快照")
    assert (v1["node_id"], v2["node_id"]) in _pairs(graph, "派生")
    assert v2["attrs"]["tree_digest"] == "b" * 40


def test_flywheel_round_gets_aggregate_attrs(tmp_path):
    fixture = _fixture(tmp_path)
    graph = _build(tmp_path, fixture)
    round_node = _one(graph, "round", "r1")
    assert round_node["attrs"]["batches"] == 1
    assert round_node["attrs"]["policy_versions"] == ["v3"]


# --------------------------------------------------------------------------- 缺口检测


def test_missing_dataset_is_reported_as_dangling(tmp_path):
    """数据被搬走后图不能静默断开，要标成 exists=false 并计入断链。"""
    _fixture(tmp_path, dataset_exists=False)
    graph = build(tmp_path / "outputs")
    dangling = [n for n in graph.nodes if n["exists"] is False]
    assert len(dangling) == 1
    assert dangling[0]["kind"] == "dataset"
    assert graph.stats["dangling"] == 1
    assert "断链   1" in format_text(graph)


def test_report_without_provenance_is_orphan(tmp_path):
    """报告里连数据集路径都没有，血缘上就无法回答「它从哪来」。"""
    loose = tmp_path / "outputs" / "loose" / "quality_report.json"
    _write_json(loose, {"generated_at": "2026-12-15T00:00:00+08:00",
                        "summary": {"total_episodes": 1}})
    graph = build(tmp_path / "outputs")
    assert graph.stats["orphan_artifacts"] == 1
    assert graph.stats["orphan_nodes"][0]["kind"] == "report"


def test_corrupt_artifacts_do_not_break_build(tmp_path):
    """单份产物损坏只影响它自己：构建不能抛，也不能把其他节点带崩。"""
    fixture = _fixture(tmp_path)
    broken = tmp_path / "outputs" / "broken" / "run_summary.json"
    broken.parent.mkdir(parents=True)
    broken.write_text("{ 这不是 JSON", encoding="utf-8")
    ledger = tmp_path / "outputs" / "work2" / "ingest_ledger.jsonl"
    ledger.parent.mkdir(parents=True)
    ledger.write_text('{"fingerprint": "ok", "batch": "b", "dataset_path": "x"}\n坏行\n',
                      encoding="utf-8")

    graph = _build(tmp_path, fixture)
    assert _kinds(graph)["run"] == 1  # 只有好的那一份 run_summary 生效
    assert _one(graph, "batch", "b")["attrs"]["status"] is None


def test_empty_outputs_returns_empty_graph(tmp_path):
    graph = build(tmp_path / "nothing")
    assert graph.nodes == [] and graph.edges == []
    assert "没有找到" in format_text(graph)
    assert "没有找到" in to_mermaid(graph)


# --------------------------------------------------------------------------- 渲染


def test_mermaid_uses_distinct_shapes_and_relation_labels(tmp_path):
    fixture = _fixture(tmp_path)
    graph = _build(tmp_path, fixture)
    mermaid = to_mermaid(graph)

    assert mermaid.startswith("flowchart LR")
    # 数据集用圆柱、快照用六边形、运行用圆角，三层一眼可分
    assert '[("gym")]' in mermaid
    assert '{{"v1"}}' in mermaid
    assert '-->|质检|' in mermaid
    assert "classDef dataset" in mermaid


def test_mermaid_truncates_large_graph_with_explicit_note(tmp_path):
    fixture = _fixture(tmp_path)
    graph = _build(tmp_path, fixture)
    mermaid = to_mermaid(graph, max_nodes=2)

    assert "已截断" in mermaid
    # 截断后不能留下指向「被裁掉的节点」的边，否则 mermaid 会画出幽灵节点
    defined = set(re.findall(r"^  (n\d+)[\[\(\{]", mermaid, flags=re.MULTILINE))
    used = set(re.findall(r"^  (n\d+) -->", mermaid, flags=re.MULTILINE))
    used |= set(re.findall(r"\| (n\d+)$", mermaid, flags=re.MULTILINE))
    assert defined and used <= defined
    assert len(defined) == 2


def test_render_json_roundtrip(tmp_path):
    fixture = _fixture(tmp_path)
    graph = _build(tmp_path, fixture)
    payload = json.loads(render(graph, "json"))
    assert payload["schema_version"] == 2
    assert payload["stats"]["nodes"] == len(payload["nodes"])
    assert {"src", "dst", "relation"} <= set(payload["edges"][0])


# --------------------------------------------------------------------------- 身份：路径 vs 内容


def test_same_path_with_changed_content_splits_dataset_nodes(tmp_path):
    """同一路径被覆盖写之后，血缘必须拆成两个数据集节点。

    只用路径做身份时，run1 的「质检」边会挂到 run2 的新内容上——图上看起来完好，
    实际是静默撒谎。这个用例钉住「内容变了就是两个节点」。
    """
    dataset = tmp_path / "data" / "gym"
    dataset.mkdir(parents=True)
    for run_name, fingerprint in (("runA", "fp-A"), ("runB", "fp-B")):
        _write_json(tmp_path / "outputs" / run_name / "quality_report.json", {
            "dataset": {"path": str(dataset), "name": "gym", "fingerprint": fingerprint},
            "summary": {"total_episodes": 1, "total_frames": 40},
        })

    graph = build(tmp_path / "outputs")

    datasets = [n for n in graph.nodes if n["kind"] == "dataset"]
    assert len(datasets) == 2
    assert {n["attrs"]["fingerprint"] for n in datasets} == {"fp-A", "fp-B"}
    assert {n["attrs"]["identity"] for n in datasets} == {"content"}
    # 冲突必须被计数并能在文本视图里看见，否则等于没修
    assert graph.stats["dataset_identity_conflicts"] == 1
    assert "身份   1 个数据集路径" in format_text(graph)


def test_same_path_with_same_fingerprint_stays_one_node(tmp_path):
    """内容没变就不能分裂：两个运行看到同一个指纹，仍然只有一个数据集节点。"""
    dataset = tmp_path / "data" / "gym"
    dataset.mkdir(parents=True)
    for run_name in ("runA", "runB"):
        _write_json(tmp_path / "outputs" / run_name / "quality_report.json", {
            "dataset": {"path": str(dataset), "name": "gym", "fingerprint": "fp-same"},
            "summary": {"total_episodes": 1},
        })

    graph = build(tmp_path / "outputs")

    assert _kinds(graph)["dataset"] == 1
    assert graph.stats["dataset_identity_conflicts"] == 0


def test_dataset_node_without_fingerprint_falls_back_to_path(tmp_path):
    """报告里没有指纹时退回路径身份，并显式标注 identity=path。"""
    dataset = tmp_path / "data" / "gym"
    dataset.mkdir(parents=True)
    _write_json(tmp_path / "outputs" / "legacy" / "quality_report.json", {
        "dataset": {"path": str(dataset), "name": "gym"},
        "summary": {"total_episodes": 1},
    })

    graph = build(tmp_path / "outputs")

    dataset_node = _one(graph, "dataset", "gym")
    assert dataset_node["attrs"]["identity"] == "path"
    assert "fingerprint" not in dataset_node["attrs"]


# --------------------------------------------------------------------------- catalog 视图


def test_catalog_registers_lineage_views(tmp_path):
    """catalog 把节点/边注册成只读视图，跨运行一条 SQL 就能查上游。"""
    pytest.importorskip("duckdb")
    fixture = _fixture(tmp_path)
    from pipeline import catalog

    conn = catalog.connect(tmp_path / "outputs", dataset=fixture["dataset"])
    kinds = {row[0] for row in conn.execute(
        "select distinct kind from lineage_nodes").fetchall()}
    assert {"dataset", "run", "report", "version"} <= kinds

    upstream = conn.execute(
        "select n.label from lineage_edges e join lineage_nodes n on n.node_id = e.src "
        "where e.relation = '质检'").fetchall()
    assert ("run1",) not in upstream  # 上游是数据集，不是运行
    assert ("gym",) in upstream
