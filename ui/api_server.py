# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""只读 HTTP API：把运行产物、复核队列、血缘和预检包成 REST。

为什么只读：本项目的写路径全部落在 CLI（`--overrides` 回灌、`versions --apply`
回滚、`ingest` 入队），这些动作需要人明确确认。API 只做查询和门禁判定，避免
出现「HTTP 请求悄悄改了数据」这种事后无法审计的操作。唯一的计算型接口
`POST /precheck` 也只读数据集、不落盘。

认证：配置 `--token`（或环境变量 `LRDQ_API_TOKEN`）后，除 `/health` 外的接口
都要求 `Authorization: Bearer <token>` 或 `X-API-Key: <token>`。`/health` 免认证
是给存活探针用的；不配 token 则完全开放，仅建议绑定 127.0.0.1。

可观测：`/metrics` 输出 Prometheus 文本格式（请求计数按路由模板聚合，不用原始
路径，避免 run_id 把标签基数打爆），另给 uptime 与索引规模两个 gauge。

跑起来：

    pip install -e .[api]
    lerobot-data-quality-api --outputs outputs --dataset-root data --port 8080
    # OpenAPI 文档：http://127.0.0.1:8080/docs

接口：

    GET  /health                       服务状态与已索引的运行数（免认证）
    GET  /metrics                      Prometheus 指标
    GET  /runs                         运行列表（状态/数据集过滤 + 分页）
    GET  /runs/{run_id}                单次运行的产物清单
    GET  /runs/{run_id}/reviews        复核队列（按处置过滤 + 分页）
    GET  /datasets                     数据集维度聚合
    GET  /lineage                      血缘图（json / mermaid）
    POST /precheck                     训练前门禁判定（受 --dataset-root 白名单限制）
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from pipeline import lineage as lineage_mod
from pipeline.precheck import precheck

LOG = logging.getLogger(__name__)

#: 版本号跟随 API 契约；字段增删时递增，便于调用方判断兼容性
API_VERSION = "1.1.0"

#: 免认证路径：存活探针在拿到凭据之前也必须能打
PUBLIC_PATHS = frozenset({"/health"})

#: 路由未匹配时的指标标签值（含 404，避免把任意扫描路径写进标签）
UNMATCHED_PATH = "/__unmatched__"


# --------------------------------------------------------------------------- 响应模型


class RunOut(BaseModel):
    """一次质检运行的摘要。"""

    run_id: str
    status: str | None = None
    mode: str | None = None
    started_at: str | None = None
    elapsed_sec: float | None = None
    exit_code: int | None = None
    episodes: int | None = None
    frames: int | None = None
    dataset_path: str | None = None
    dataset_name: str | None = None
    output_dir: str
    reports: dict[str, str] = Field(default_factory=dict)
    degraded_reasons: list[str] = Field(default_factory=list)


class RunPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[RunOut]


class ReviewPage(BaseModel):
    run_id: str
    path: str
    total: int
    limit: int
    offset: int
    #: 行内容按 CSV 原样返回。列集合随规则演进，这里不锁死 schema
    items: list[dict[str, str]]


class DatasetOut(BaseModel):
    name: str
    path: str
    runs: int
    last_started_at: str | None = None


class PrecheckIn(BaseModel):
    dataset_path: str
    #: strict=True 时，存在阻断项就返回 409 而不是 200
    strict: bool = False


# --------------------------------------------------------------------------- 索引


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        LOG.debug("跳过无法解析的 %s", path)
        return None
    return data if isinstance(data, dict) else None


def _scan_runs(outputs: list[Path]) -> dict[str, dict[str, Any]]:
    """扫 run_summary.json 建运行索引。

    只用这一个文件：它是 main.py 每次运行结束时原子写入的汇总，字段足够回答
    「哪次运行、什么状态、产物在哪」。血缘、报告细节留给各自的接口现算。
    """
    runs: dict[str, dict[str, Any]] = {}
    for root in outputs:
        if not root.is_dir():
            continue
        for path in root.rglob("run_summary.json"):
            data = _read_json(path)
            if not data:
                continue
            out_dir = str(data.get("output_dir") or path.parent)
            run_id = str(data.get("run_id") or path.parent.name)
            dataset_path = data.get("dataset_path")
            runs[run_id] = {
                "run_id": run_id,
                "status": data.get("status"),
                "mode": data.get("mode"),
                "started_at": data.get("started_at"),
                "elapsed_sec": data.get("elapsed_sec"),
                "exit_code": data.get("exit_code"),
                "episodes": data.get("episodes"),
                "frames": data.get("frames"),
                "dataset_path": dataset_path,
                "dataset_name": Path(str(dataset_path)).name if dataset_path else None,
                "output_dir": out_dir,
                # 只保留真实存在的产物路径，null 不进响应
                "reports": {k: str(v) for k, v in (data.get("reports") or {}).items() if v},
                "degraded_reasons": [str(x) for x in (data.get("degraded_reasons") or [])],
            }
    return runs


class _RunIndex:
    """带 TTL 的运行索引。

    每个请求都全量扫盘在几十次运行的量级上还能接受，但接口一旦被轮询就会变成
    磁盘噪音。这里按 ttl 缓存，并保留 `refresh=true` 让调用方强制刷新——宁可让
    调用方显式要求，也不做「看起来实时、实际有延迟」的假象。
    """

    def __init__(self, outputs: list[Path], ttl: float = 5.0) -> None:
        self.outputs = outputs
        self.ttl = ttl
        self._runs: dict[str, dict[str, Any]] = {}
        self._loaded_at = 0.0

    def runs(self, *, refresh: bool = False) -> dict[str, dict[str, Any]]:
        stale = time.monotonic() - self._loaded_at > self.ttl
        if refresh or stale or not self._runs:
            self._runs = _scan_runs(self.outputs)
            self._loaded_at = time.monotonic()
        return self._runs

    def get(self, run_id: str) -> dict[str, Any]:
        run = self.runs().get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"没有这个 run_id：{run_id}")
        return run


# --------------------------------------------------------------------------- 认证与指标


def _authorized(request: Request, token: str) -> bool:
    """校验凭据：`Authorization: Bearer` 与 `X-API-Key` 二选一。

    用 compare_digest 做定长比较，避免按字节短路泄露前缀。
    """
    header = request.headers.get("authorization", "")
    if header[:7].lower() == "bearer ":
        return hmac.compare_digest(header[7:].strip(), token)
    key = request.headers.get("x-api-key", "")
    return bool(key) and hmac.compare_digest(key, token)


def _escape_label(value: str) -> str:
    """Prometheus 文本格式里标签值只需转义反斜杠、双引号与换行。"""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class _Metrics:
    """进程内计数器：按 (方法, 路由模板, 状态码) 累计请求数。

    用路由模板而不是原始路径做标签：`/runs/{run_id}` 会随运行数无限膨胀，
    而 `/runs/20261216-101500-1234` 这种标签一旦进 TSDB 就再也删不掉。
    进程内计数在重启后归零，这是刻意的——跨重启的持久化交给 Prometheus 自己算。

    请求分布在线程池里（FastAPI 把同步端点丢到 threadpool），所以读写都持锁。
    """

    def __init__(self) -> None:
        self._counts: dict[tuple[str, str, int], int] = {}
        self._lock = threading.Lock()
        self.started_at = time.monotonic()

    def record(self, method: str, path: str, status: int) -> None:
        with self._lock:
            key = (method, path, status)
            self._counts[key] = self._counts.get(key, 0) + 1

    def render(self, *, runs_indexed: int, precheck_enabled: bool,
               auth_required: bool) -> str:
        with self._lock:
            snapshot = sorted(self._counts.items())
        lines = [
            "# HELP lrdq_api_requests_total 按路由模板与状态码累计的请求数",
            "# TYPE lrdq_api_requests_total counter",
        ]
        for (method, path, status), count in snapshot:
            lines.append(
                f'lrdq_api_requests_total{{method="{_escape_label(method)}",'
                f'path="{_escape_label(path)}",status="{status}"}} {count}'
            )
        lines += [
            "# HELP lrdq_api_uptime_seconds 进程启动至今的秒数",
            "# TYPE lrdq_api_uptime_seconds gauge",
            f"lrdq_api_uptime_seconds {time.monotonic() - self.started_at:.3f}",
            "# HELP lrdq_api_runs_indexed 当前索引到的运行数",
            "# TYPE lrdq_api_runs_indexed gauge",
            f"lrdq_api_runs_indexed {runs_indexed}",
            "# HELP lrdq_api_precheck_enabled 预检接口是否开放（1/0）",
            "# TYPE lrdq_api_precheck_enabled gauge",
            f"lrdq_api_precheck_enabled {int(precheck_enabled)}",
            "# HELP lrdq_api_auth_required 是否要求 API 凭据（1/0）",
            "# TYPE lrdq_api_auth_required gauge",
            f"lrdq_api_auth_required {int(auth_required)}",
        ]
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- 路径白名单


def _is_within(path: Path, root: Path) -> bool:
    """path 是否落在 root 内。Windows 上 Path 的分段比较本身忽略大小写。"""
    try:
        return path.is_relative_to(root)
    except (OSError, ValueError):  # pragma: no cover - 极端路径
        return False


def _resolve_allowed(raw: str, allowed: list[Path]) -> Path:
    """把请求里的路径解析成真实目录，并限制在允许的根目录内。

    没有白名单就直接拒绝：否则这个接口等于把整个文件系统开放给任何能访问端口的
    人。相对路径依次在每个允许根下尝试，找不到再报 404。
    """
    if not allowed:
        raise HTTPException(status_code=403,
                            detail="未配置 --dataset-root，预检接口关闭（避免开放任意路径读取）")
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        for root in allowed:
            trial = (root / candidate).resolve()
            if trial.is_dir() and _is_within(trial, root):
                return trial
        raise HTTPException(status_code=404, detail=f"在允许的根目录下找不到：{raw}")
    resolved = candidate.resolve()
    if not resolved.is_dir():
        raise HTTPException(status_code=404, detail=f"目录不存在：{raw}")
    for root in allowed:
        if _is_within(resolved, root):
            return resolved
    raise HTTPException(status_code=403, detail=f"路径不在允许的根目录内：{raw}")


# --------------------------------------------------------------------------- 复核队列


def _read_review_rows(path: Path) -> list[dict[str, str]]:
    """读复核队列 CSV，所有列按字符串返回，空值保持空串（不变成 NaN）。"""
    import pandas as pd

    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    return [{str(k): str(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


# --------------------------------------------------------------------------- 应用装配


def create_app(
    outputs: str | Path | list[str | Path],
    *,
    dataset_roots: list[str | Path] | None = None,
    index_ttl: float = 5.0,
    api_token: str | None = None,
) -> FastAPI:
    """装配 FastAPI 应用。拆成函数是为了测试能直接拿到 app，不走 uvicorn。

    ``api_token`` 为空表示不启用认证（本机开发/CI）；配置后除 ``/health`` 外
    全部接口都要凭据。
    """
    roots = [Path(p).expanduser() for p in _as_list(outputs)]
    allowed = [Path(p).expanduser().resolve() for p in (dataset_roots or [])]
    index = _RunIndex(roots, ttl=index_ttl)
    token = (api_token or "").strip() or None
    metrics = _Metrics()

    app = FastAPI(
        title="lerobot-data-quality API",
        version=API_VERSION,
        description="机器人训练数据的运行产物、复核队列、血缘与训练前预检（只读）",
    )

    @app.middleware("http")
    async def guard_and_count(request: Request, call_next):
        """一个中间件同时管两件事：先认证，再计数。

        放在中间件而不是依赖注入：以后新增的接口默认就受保护，不会有人漏加依赖；
        404 与 401 也会被计数，排障时能看到「谁在扫接口」。
        """
        if token and request.url.path not in PUBLIC_PATHS \
                and not _authorized(request, token):
            response = JSONResponse(
                {"detail": "缺少或无效的 API 凭据"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        else:
            response = await call_next(request)
        route = request.scope.get("route")
        metrics.record(request.method, getattr(route, "path", None) or UNMATCHED_PATH,
                       response.status_code)
        return response

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {"service": "lerobot-data-quality", "version": API_VERSION,
                "docs": "/docs", "openapi": "/openapi.json"}

    @app.get("/health")
    def health() -> dict[str, Any]:
        runs = index.runs()
        return {
            "status": "ok",
            "outputs": [str(p) for p in roots],
            "dataset_roots": [str(p) for p in allowed],
            "runs_indexed": len(runs),
            "precheck_enabled": bool(allowed),
            "auth_required": token is not None,
        }

    @app.get("/metrics")
    def prometheus_metrics() -> PlainTextResponse:
        """Prometheus 抓取端点（文本格式 0.0.4）。

        本次抓取自身的计数在这一轮还看不到（中间件在返回后才记账），下一次抓取
        才会出现——这是所有「自计数」指标的共同特性，不影响趋势判断。
        """
        return PlainTextResponse(
            metrics.render(runs_indexed=len(index.runs()),
                           precheck_enabled=bool(allowed),
                           auth_required=token is not None),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/runs", response_model=RunPage)
    def list_runs(
        status: str | None = Query(default=None, description="按运行状态过滤，如 ok / degraded / reused"),
        dataset: str | None = Query(default=None, description="按数据集名过滤（子串匹配）"),
        limit: int = Query(default=50, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
        refresh: bool = Query(default=False, description="跳过 TTL 缓存重新扫盘"),
    ) -> RunPage:
        items = list(index.runs(refresh=refresh).values())
        if status:
            items = [item for item in items if str(item.get("status")) == status]
        if dataset:
            needle = dataset.lower()
            items = [item for item in items
                     if needle in str(item.get("dataset_name") or "").lower()]
        # 新运行在前；缺 started_at 的旧记录排在末尾
        items.sort(key=lambda item: str(item.get("started_at") or ""), reverse=True)
        total = len(items)
        return RunPage(total=total, limit=limit, offset=offset,
                       items=items[offset:offset + limit])

    @app.get("/runs/{run_id}", response_model=RunOut)
    def get_run(run_id: str) -> dict[str, Any]:
        return index.get(run_id)

    @app.get("/runs/{run_id}/reviews", response_model=ReviewPage)
    def get_reviews(
        run_id: str,
        disposition: str | None = Query(default=None,
                                        description="过滤处置：keep / repair / review / drop（匹配 suggested 或人工填写）"),
        filled: bool = Query(default=False, description="只看已填 reviewer_disposition 的行"),
        limit: int = Query(default=100, ge=1, le=2000),
        offset: int = Query(default=0, ge=0),
    ) -> ReviewPage:
        run = index.get(run_id)
        raw_path = run["reports"].get("review_queue")
        if not raw_path:
            raise HTTPException(status_code=404, detail=f"运行 {run_id} 没有复核队列")
        path = Path(raw_path)
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"复核队列文件不存在：{raw_path}")

        rows = _read_review_rows(path)
        if disposition:
            needle = disposition.lower()
            rows = [row for row in rows
                    if needle == row.get("suggested_disposition", "").lower()
                    or needle == row.get("reviewer_disposition", "").lower()]
        if filled:
            rows = [row for row in rows if row.get("reviewer_disposition", "").strip()]
        total = len(rows)
        return ReviewPage(run_id=run_id, path=str(path), total=total, limit=limit,
                          offset=offset, items=rows[offset:offset + limit])

    @app.get("/datasets", response_model=list[DatasetOut])
    def list_datasets() -> list[DatasetOut]:
        buckets: dict[str, dict[str, Any]] = {}
        for run in index.runs().values():
            name = run.get("dataset_name")
            path = run.get("dataset_path")
            if not name or not path:
                continue
            bucket = buckets.setdefault(name, {"name": name, "path": path, "runs": 0,
                                               "last_started_at": None})
            bucket["runs"] += 1
            started = run.get("started_at")
            if started and (bucket["last_started_at"] is None
                            or str(started) > str(bucket["last_started_at"])):
                bucket["last_started_at"] = started
        return [DatasetOut(**bucket) for bucket in
                sorted(buckets.values(), key=lambda b: (-b["runs"], b["name"]))]

    @app.get("/lineage")
    def get_lineage(
        format: Literal["json", "mermaid"] = Query(default="json"),
        max_nodes: int = Query(default=80, ge=2, le=2000),
    ):
        graph = lineage_mod.build(roots, datasets=allowed)
        if format == "mermaid":
            return PlainTextResponse(lineage_mod.to_mermaid(graph, max_nodes=max_nodes))
        return graph.to_dict()

    @app.post("/precheck")
    def run_precheck(payload: PrecheckIn):
        target = _resolve_allowed(payload.dataset_path, allowed)
        try:
            # 统一用非 strict 跑完，拿到完整结论后再决定 HTTP 语义：
            # strict 只是「是否把阻断项升级成错误码」，不该影响返回内容。
            result = precheck(target)
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        body = result.as_dict()
        if payload.strict and not result.ok:
            raise HTTPException(status_code=409, detail=body)
        return body

    return app


def _as_list(value: str | Path | list[str | Path]) -> list[str | Path]:
    if isinstance(value, (str, Path)):
        return [value]
    return list(value)


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    import uvicorn  # 延迟导入：只做测试时不需要拉起服务端

    parser = argparse.ArgumentParser(
        prog="lerobot-data-quality-api",
        description="只读 HTTP API：运行产物 / 复核队列 / 血缘 / 训练前预检",
    )
    parser.add_argument("--outputs", nargs="+", default=["outputs"],
                        help="运行输出目录（可多个）")
    parser.add_argument("--dataset-root", nargs="*", default=[], dest="dataset_roots",
                        help="允许预检的根目录；不配置时 POST /precheck 关闭")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认仅本机）")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--token", default=os.environ.get("LRDQ_API_TOKEN", ""),
                        help="API 访问令牌（默认读环境变量 LRDQ_API_TOKEN）；留空则关闭认证")
    parser.add_argument("--verbose", "-v", action="store_true", help="输出 DEBUG 日志")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")
    app = create_app(args.outputs, dataset_roots=args.dataset_roots, api_token=args.token)
    if not args.token:
        # 不配 token 也能用，但必须让这件事在日志里可见，避免「以为有认证」
        LOG.warning("未启用 API 认证：任何能访问该端口的人都能读产物，仅建议绑定 127.0.0.1")
    LOG.info("API 已启动：http://%s:%s/docs（outputs=%s，预检白名单=%s，认证=%s）",
             args.host, args.port, [str(p) for p in args.outputs],
             [str(Path(p).resolve()) for p in args.dataset_roots] or "关闭",
             "开启" if args.token else "关闭")
    # log_config=None 让 uvicorn 复用上面的 logging 配置，否则会出现两套格式
    uvicorn.run(app, host=args.host, port=args.port, log_config=None)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    sys.exit(main())
