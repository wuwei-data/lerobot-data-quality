"""可写元数据表的单测：幂等 upsert、血缘整体替换、跨进程持久化、CLI 固化。

duckdb 是可选依赖，未安装时整组跳过（与 test_catalog 一致，主链路不依赖它）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")

from pipeline import metadata  # noqa: E402
from pipeline.catalog import main as catalog_main  # noqa: E402
from pipeline.metadata import (  # noqa: E402
    MetadataStore,
    discover_runs,
    record_run,
    record_versions,
    run_id_of,
)
from pipeline.versions import DatasetVersionStore  # noqa: E402


def _write_run(
    root: Path,
    run: str = "run_a",
    *,
    status: str = "ok",
    with_summary: bool = True,
    with_ledger: bool = True,
) -> Path:
    """造一份运行产物：run_summary + 质检报告 + 血缘 ledger。"""
    out = root / run
    out.mkdir(parents=True, exist_ok=True)
    if with_summary:
        (out / metadata.RUN_SUMMARY).write_text(json.dumps({
            "run_id": f"{run}-20261216",
            "started_at": "2026-12-16T10:00:00",
            "dataset_path": str(root / "dataset"),
            "output_dir": str(out),
            "mode": "full",
            "episodes": 4,
            "frames": 400,
            "status": status,
            "exit_code": 0,
        }, ensure_ascii=False), encoding="utf-8")
    (out / metadata.QUALITY_REPORT).write_text(json.dumps({
        "generated_at": "2026-12-16T10:01:00",
        "summary": {
            "total_episodes": 4, "valid_episodes": 3, "invalid_episodes": 1,
            "valid_ratio": 0.75, "health_level": "warning",
            "remaining_episodes": 3, "remaining_frames": 300,
            "disposition": {"keep": 3, "review": 1},
        },
    }, ensure_ascii=False), encoding="utf-8")
    if with_ledger:
        (out / "ingest_ledger.jsonl").write_text(
            json.dumps({"batch": run, "status": "ok", "episodes": 4}) + "\n",
            encoding="utf-8",
        )
    return out


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return _write_run(tmp_path / "outputs")


@pytest.fixture
def store(tmp_path: Path):
    with MetadataStore(tmp_path / "metadata.duckdb") as opened:
        yield opened


# -- 写入语义 -------------------------------------------------------------


def test_record_run_fills_columns_from_artifacts(store: MetadataStore, run_dir: Path):
    row = record_run(store, run_dir)
    assert row is not None

    result = store.query("select run_id, status, frames, health_level, valid_ratio, "
                         "remaining_frames, disposition_json from runs").fetchone()
    assert result[0] == "run_a-20261216"          # 优先用 run_summary 的 run_id
    assert result[1] == "ok"
    assert result[2] == 400
    assert result[3] == "warning"
    assert result[4] == pytest.approx(0.75)
    assert result[5] == 300
    assert json.loads(result[6]) == {"keep": 3, "review": 1}


def test_record_run_is_idempotent_and_updates(store: MetadataStore, run_dir: Path):
    """增量重跑会反复触碰同一个输出目录：重录必须是更新而不是新增。"""
    record_run(store, run_dir)
    _write_run(run_dir.parent, "run_a", status="degraded")
    record_run(store, run_dir)

    assert store.counts()["runs"] == 1
    assert store.query("select status from runs").fetchone()[0] == "degraded"


def test_missing_summary_marks_status_unknown(tmp_path: Path, store: MetadataStore):
    out = _write_run(tmp_path / "outputs", with_summary=False)
    record_run(store, out)

    status, episodes = store.query("select status, episodes from runs").fetchone()
    # 没有 run_summary 时不能假装成功；episodes 退回报告里的 total_episodes
    assert status == "unknown"
    assert episodes == 4


def test_replace_lineage_drops_removed_rows(store: MetadataStore):
    """重跑后消失的产物不能留残影，否则血缘图会长出已不存在的节点。"""
    node = {"node_id": "report:a", "kind": "report", "kind_label": "质检报告",
            "label": "quality_report.json", "path": "/tmp/a.json", "exists": True,
            "attrs_json": "{}"}
    edge = {"src": "report:a", "dst": "run:a", "relation": "derived_from"}
    store.replace_lineage("run_a", [node, {**node, "node_id": "report:b"}], [edge])
    assert store.counts()["lineage_nodes"] == 2
    assert store.counts()["lineage_edges"] == 1

    store.replace_lineage("run_a", [node], [])       # 第二次只剩一个节点、无边
    assert store.counts()["lineage_nodes"] == 1
    assert store.counts()["lineage_edges"] == 0


def test_record_run_does_not_duplicate_lineage(store: MetadataStore, run_dir: Path):
    """同一个 run 重录，血缘行数保持不变（按 run 归档而不是追加）。"""
    record_run(store, run_dir)
    first = store.counts()
    record_run(store, run_dir)
    assert store.counts() == first
    assert first["lineage_nodes"] > 0


def test_record_run_skips_dir_without_artifacts(tmp_path: Path, store: MetadataStore):
    empty = tmp_path / "outputs" / "empty"
    empty.mkdir(parents=True)
    assert record_run(store, empty) is None
    assert store.counts()["runs"] == 0


# -- 持久化与查询 ---------------------------------------------------------


def test_store_persists_across_reopen(tmp_path: Path, run_dir: Path):
    db = tmp_path / "metadata.duckdb"
    with MetadataStore(db) as opened:
        record_run(opened, run_dir)

    with MetadataStore(db) as reopened:      # 新进程/新连接看到的是同一份状态
        assert reopened.counts()["runs"] == 1
        assert reopened.query("select count(*) from runs").fetchone()[0] == 1


def test_query_joins_runs_and_lineage(store: MetadataStore, run_dir: Path):
    record_run(store, run_dir)
    rows = store.query(
        "select r.health_level, count(distinct e.src) as sources "
        "from runs r join lineage_edges e on e.run_id = r.run_id "
        "where r.status = 'ok' group by 1"
    ).fetchall()
    assert rows and rows[0][0] == "warning" and rows[0][1] >= 1


def test_run_id_is_stable_for_same_directory(tmp_path: Path):
    out = _write_run(tmp_path / "outputs", with_summary=False)
    assert run_id_of(out) == run_id_of(out)
    other = _write_run(tmp_path / "outputs", "run_b", with_summary=False)
    assert run_id_of(out) != run_id_of(other)


def test_discover_runs_walks_nested_outputs(tmp_path: Path):
    _write_run(tmp_path / "outputs", "run_a")
    _write_run(tmp_path / "outputs" / "badcase_audit", "droid_100")
    (tmp_path / "outputs" / "run_a" / "cleaned_dataset").mkdir()

    found = discover_runs(tmp_path / "outputs")
    assert [path.name for path in found] == ["droid_100", "run_a"]


# -- 版本快照 -------------------------------------------------------------


def test_record_versions_indexes_snapshots(tmp_path: Path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "meta.json").write_text("{}", encoding="utf-8")
    versions = DatasetVersionStore(dataset)
    versions.snapshot("初始版本")
    (dataset / "meta.json").write_text('{"x": 1}', encoding="utf-8")
    latest = versions.snapshot("改一版")

    with MetadataStore(tmp_path / "metadata.duckdb") as store:
        assert record_versions(store, dataset) == 2
        assert store.latest_version(dataset) == latest["version_id"]
        num_files, size = store.query(
            f"select num_files, bytes from versions where version_id = '{latest['version_id']}'"
        ).fetchone()
        assert num_files >= 1 and size > 0
        # 重录同一批快照不新增行
        assert record_versions(store, dataset) == 2
        assert store.counts()["versions"] == 2


def test_record_versions_without_store_is_noop(tmp_path: Path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    with MetadataStore(tmp_path / "metadata.duckdb") as store:
        assert record_versions(store, dataset) == 0


# -- CLI ------------------------------------------------------------------


def test_cli_records_and_queries(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    outputs = tmp_path / "outputs"
    out = _write_run(outputs)
    db = tmp_path / "metadata.duckdb"

    code = catalog_main([
        "--outputs", str(outputs), "--db", str(db),
        "--record", str(out),
        "--sql", "select count(*) from runs",
    ])
    printed = capsys.readouterr().out
    assert code == 0
    assert "已固化 1 个运行" in printed

    with MetadataStore(db) as store:
        assert store.counts()["runs"] == 1


def test_cli_record_requires_file_db(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    outputs = tmp_path / "outputs"
    _write_run(outputs)
    code = catalog_main(["--outputs", str(outputs), "--record", str(outputs)])
    assert code == 2
    assert "需要 --db" in capsys.readouterr().out
