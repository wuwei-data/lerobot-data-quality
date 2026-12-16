# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""只读 HTTP API（ui.api_server）的单测。

走 FastAPI 的 TestClient，测的是 HTTP 这一层：状态码、分页、过滤、路径白名单、
OpenAPI 是否可用。预检的真实判定由 tests/test_precheck.py 覆盖，这里只用假结果
验证「strict 把阻断项升级成 409」这一条映射规则。

fastapi 是可选依赖（pip install -e .[api]），未安装时整组跳过。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from pipeline.precheck import PrecheckResult  # noqa: E402
from ui import api_server  # noqa: E402
from ui.api_server import create_app  # noqa: E402

from conftest import build_dataset, smooth_episode  # noqa: E402

REVIEW_HEADER = ("episode_index,suggested_disposition,reviewer_disposition,"
                 "reviewer_note,reason")


def _write_run(
    root: Path,
    run_id: str,
    *,
    dataset_path: Path,
    status: str = "ok",
    started_at: str = "2026-12-15T12:00:00+08:00",
    reviews: list[tuple[int, str, str]] | None = None,
    cleaned: bool = True,
) -> Path:
    """造一次运行的产物：run_summary + 复核队列 + 报告（+ 清洗目录）。"""
    out = root / run_id
    out.mkdir(parents=True, exist_ok=True)
    rows = reviews or []
    queue = out / "review_queue.csv"
    queue.write_text("\n".join(
        [REVIEW_HEADER] + [f'{ep},{sug},{filled},"",joint_jump' for ep, sug, filled in rows]
    ) + "\n", encoding="utf-8-sig")

    report = out / "quality_report.json"
    report.write_text(json.dumps({
        "generated_at": started_at,
        "dataset": {"path": str(dataset_path), "name": dataset_path.name,
                    "fingerprint": "fp"},
        "summary": {"total_episodes": 2, "total_frames": 80,
                    "disposition": {"keep": 1, "repair": 0, "review": 1, "drop": 0}},
    }, ensure_ascii=False), encoding="utf-8")

    cleaned_dir = out / "cleaned_dataset"
    if cleaned:
        cleaned_dir.mkdir(exist_ok=True)

    (out / "run_summary.json").write_text(json.dumps({
        "run_id": run_id,
        "started_at": started_at,
        "dataset_path": str(dataset_path),
        "output_dir": str(out),
        "mode": "full",
        "episodes": 2,
        "frames": 80,
        "status": status,
        "exit_code": 0,
        "elapsed_sec": 3.2,
        "degraded_reasons": ["cleaner"] if status == "degraded" else [],
        "reports": {
            "quality_report": str(report),
            "review_queue": str(queue),
            "cleaned_dataset": str(cleaned_dir) if cleaned else None,
        },
    }, ensure_ascii=False), encoding="utf-8")
    return out


@pytest.fixture
def workspace(tmp_path: Path) -> dict[str, Path]:
    outputs = tmp_path / "outputs"
    dataset_a = tmp_path / "data" / "gym_a"
    dataset_b = tmp_path / "data" / "gym_b"
    dataset_a.mkdir(parents=True)
    dataset_b.mkdir(parents=True)
    _write_run(outputs, "run_a", dataset_path=dataset_a,
               reviews=[(0, "review", ""), (1, "drop", "keep")],
               started_at="2026-12-15T10:00:00+08:00")
    _write_run(outputs, "run_b", dataset_path=dataset_b, status="degraded",
               reviews=[(0, "review", "review")],
               started_at="2026-12-15T12:00:00+08:00")
    return {"outputs": outputs, "data": tmp_path / "data",
            "dataset_a": dataset_a, "dataset_b": dataset_b}


def _client(workspace: dict[str, Path], *, with_roots: bool = True) -> TestClient:
    roots = [workspace["data"]] if with_roots else []
    return TestClient(create_app(workspace["outputs"], dataset_roots=roots, index_ttl=0))


# --------------------------------------------------------------------------- 基础


def test_health_reports_roots_and_index(workspace):
    body = _client(workspace).get("/health").json()
    assert body["status"] == "ok"
    assert body["runs_indexed"] == 2
    assert body["precheck_enabled"] is True


def test_openapi_lists_all_endpoints(workspace):
    schema = _client(workspace).get("/openapi.json").json()
    paths = set(schema["paths"])
    assert {"/runs", "/runs/{run_id}", "/runs/{run_id}/reviews",
            "/datasets", "/lineage", "/precheck", "/health"} <= paths


# --------------------------------------------------------------------------- 运行列表


def test_runs_sorted_newest_first_and_filterable(workspace):
    client = _client(workspace)
    body = client.get("/runs").json()
    assert body["total"] == 2
    assert [item["run_id"] for item in body["items"]] == ["run_b", "run_a"]

    degraded = client.get("/runs", params={"status": "degraded"}).json()
    assert [item["run_id"] for item in degraded["items"]] == ["run_b"]

    by_dataset = client.get("/runs", params={"dataset": "gym_a"}).json()
    assert [item["run_id"] for item in by_dataset["items"]] == ["run_a"]


def test_runs_pagination_keeps_total(workspace):
    body = _client(workspace).get("/runs", params={"limit": 1, "offset": 1}).json()
    assert body["total"] == 2 and body["limit"] == 1 and body["offset"] == 1
    assert [item["run_id"] for item in body["items"]] == ["run_a"]


def test_run_detail_and_404(workspace):
    client = _client(workspace)
    detail = client.get("/runs/run_a").json()
    assert detail["dataset_name"] == "gym_a"
    assert detail["reports"]["cleaned_dataset"].endswith("cleaned_dataset")
    assert client.get("/runs/nope").status_code == 404


# --------------------------------------------------------------------------- 复核队列


def test_reviews_filter_by_disposition_and_filled(workspace):
    client = _client(workspace)
    body = client.get("/runs/run_a/reviews").json()
    assert body["total"] == 2

    dropped = client.get("/runs/run_a/reviews", params={"disposition": "drop"}).json()
    assert dropped["total"] == 1
    assert dropped["items"][0]["episode_index"] == "1"

    # 人工已填的行：run_a 只有 episode 1
    filled = client.get("/runs/run_a/reviews", params={"filled": True}).json()
    assert [row["episode_index"] for row in filled["items"]] == ["1"]


def test_reviews_pagination_and_missing_queue(workspace):
    client = _client(workspace)
    page = client.get("/runs/run_a/reviews", params={"limit": 1, "offset": 1}).json()
    assert page["total"] == 2 and page["items"][0]["episode_index"] == "1"

    # 把队列删掉：接口要报 404，而不是抛文件不存在异常
    Path(page["path"]).unlink()
    assert client.get("/runs/run_a/reviews").status_code == 404


# --------------------------------------------------------------------------- 数据集与血缘


def test_datasets_aggregation(workspace):
    body = _client(workspace).get("/datasets").json()
    assert [item["name"] for item in body] == ["gym_a", "gym_b"]
    assert body[0]["runs"] == 1 and body[0]["last_started_at"].startswith("2026-12-15T10")


def test_lineage_json_and_mermaid(workspace):
    client = _client(workspace)
    graph = client.get("/lineage").json()
    kinds = {node["kind"] for node in graph["nodes"]}
    assert {"dataset", "run", "report"} <= kinds
    assert graph["stats"]["nodes"] == len(graph["nodes"])

    mermaid = client.get("/lineage", params={"format": "mermaid", "max_nodes": 20})
    assert mermaid.status_code == 200
    assert mermaid.text.startswith("flowchart LR")


# --------------------------------------------------------------------------- 预检门禁


def test_precheck_disabled_without_dataset_roots(workspace):
    response = _client(workspace, with_roots=False).post(
        "/precheck", json={"dataset_path": str(workspace["dataset_a"])})
    assert response.status_code == 403


def test_precheck_rejects_path_outside_allowed_roots(workspace, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    response = _client(workspace).post("/precheck", json={"dataset_path": str(outside)})
    assert response.status_code == 403


def test_precheck_runs_on_real_dataset(workspace):
    """相对路径按允许根解析，走真实预检链路（只读）。"""
    dataset = workspace["data"] / "real"
    build_dataset(dataset, {0: smooth_episode(40), 1: smooth_episode(40, offset=0.3)})

    response = _client(workspace).post("/precheck", json={"dataset_path": "real"})
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["total_episodes"] == 2


def test_precheck_strict_maps_blocking_to_409(workspace, monkeypatch):
    """strict 只改变 HTTP 语义，不改变返回内容：这里用假结果验证映射规则。"""
    fake = PrecheckResult(dataset_path=str(workspace["dataset_a"]), ok=False,
                          total_episodes=1, total_frames=10, keep=0, repair=0,
                          review=0, drop=1, message="存在 drop 级 episode")
    monkeypatch.setattr(api_server, "precheck", lambda *_args, **_kwargs: fake)

    client = _client(workspace)
    assert client.post("/precheck",
                       json={"dataset_path": "gym_a"}).status_code == 200
    strict = client.post("/precheck", json={"dataset_path": "gym_a", "strict": True})
    assert strict.status_code == 409
    assert strict.json()["detail"]["disposition"]["drop"] == 1


# --------------------------------------------------------------------------- 认证


TOKEN = "s3cret-token"


def _secured(workspace: dict[str, Path]) -> TestClient:
    return TestClient(create_app(workspace["outputs"], dataset_roots=[workspace["data"]],
                                 index_ttl=0, api_token=TOKEN))


def test_without_token_stays_open(workspace):
    """不配 token 时保持原行为（本机开发/CI），但要在 /health 里如实声明。"""
    client = _client(workspace)
    assert client.get("/runs").status_code == 200
    assert client.get("/health").json()["auth_required"] is False


def test_token_required_but_health_stays_public(workspace):
    """探针在拿到凭据之前必须能打 /health，所以它是唯一的免认证路径。"""
    client = _secured(workspace)
    denied = client.get("/runs")
    assert denied.status_code == 401
    assert denied.headers["www-authenticate"] == "Bearer"

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["auth_required"] is True


def test_bearer_and_api_key_both_accepted(workspace):
    client = _secured(workspace)
    assert client.get("/runs", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
    assert client.get("/runs", headers={"X-API-Key": TOKEN}).status_code == 200


def test_wrong_token_rejected(workspace):
    client = _secured(workspace)
    assert client.get("/runs", headers={"X-API-Key": "nope"}).status_code == 401
    assert client.get("/runs", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_protected_endpoints_include_post_and_docs(workspace):
    """中间件而不是逐个依赖：新接口、POST、OpenAPI 文档默认都受保护。"""
    client = _secured(workspace)
    assert client.post("/precheck", json={"dataset_path": "gym_a"}).status_code == 401
    assert client.get("/openapi.json").status_code == 401


# --------------------------------------------------------------------------- 指标


def test_metrics_requires_token_when_auth_enabled(workspace):
    client = _secured(workspace)
    assert client.get("/metrics").status_code == 401

    ok = client.get("/metrics", headers={"X-API-Key": TOKEN})
    assert ok.status_code == 200
    assert ok.headers["content-type"].startswith("text/plain")
    assert "lrdq_api_auth_required 1" in ok.text


def test_metrics_count_by_route_template(workspace):
    client = _client(workspace)
    client.get("/runs")
    client.get("/runs")
    client.get("/runs/run_a")
    client.get("/runs/missing")          # 命中路由但 404，也要计数
    client.get("/no-such-endpoint")      # 未匹配路由归到 __unmatched__
    text = client.get("/metrics").text

    assert 'lrdq_api_requests_total{method="GET",path="/runs",status="200"} 2' in text
    assert 'path="/runs/{run_id}",status="200"' in text
    assert 'path="/runs/{run_id}",status="404"' in text
    assert 'path="/__unmatched__",status="404"' in text
    # 标签只放路由模板：具体 run_id 一旦进指标，基数会随运行数无限膨胀
    counts = text.split("lrdq_api_uptime_seconds")[0]
    assert "run_a" not in counts and "missing" not in counts


def test_metrics_gauges_reflect_configuration(workspace):
    client = _client(workspace)
    text = client.get("/metrics").text
    assert "lrdq_api_runs_indexed 2" in text
    assert "lrdq_api_precheck_enabled 1" in text
    assert "lrdq_api_auth_required 0" in text
    assert "lrdq_api_uptime_seconds" in text
