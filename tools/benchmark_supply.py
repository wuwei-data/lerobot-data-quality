#!/usr/bin/env python3
"""训练侧供给的吞吐基准：四种读法对比帧吞吐、峰值内存与真实读放大。

对比的四种写法都是「训练脚本里真实会出现的」：

    naive-pandas  逐集 pandas.read_parquet(全列) 后按行区间切——最直观，也最容易拖垮 IO
    naive-pyarrow 逐集 pyarrow 只读需要的列，但仍整文件读入再切——有列裁剪，没有行组复用
    supply        pipeline.supply：索引定位 + 行组合并 + 行组缓存 + 线程预取
    in-memory     全量一次读进内存再切片——内存换 IO 的上限参照

每种写法在独立子进程里跑：峰值 RSS 与分配器缓存不会互相污染，父进程只负责汇总。

    python tools/benchmark_supply.py --dataset data/libero --batch-frames 1024 --epochs 2
    python tools/benchmark_supply.py --dataset outputs/cleaned_dataset --json-out /tmp/supply.json

读放大口径：physical_mb 是真正从 parquet 里解出来的压缩字节（按 row group 计），
amplification 是为交付 1 行而读了多少行。两者都能说明「缓存/合并到底有没有生效」。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # 直接 `python tools/xxx.py` 时也能 import pipeline
    sys.path.insert(0, str(ROOT))

METHODS = ("naive-pandas", "naive-pyarrow", "supply", "in-memory")
DEFAULT_COLUMNS = ["observation.state", "action"]


# --------------------------------------------------------------------------- 进程内工具


class _PeakRSS(threading.Thread):
    """后台采样当前进程 RSS 峰值；缺 psutil 时整体降级为 0。"""

    def __init__(self, interval: float = 0.01) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.peak = 0
        self._stop_event = threading.Event()

    def start(self) -> None:
        try:
            import psutil  # noqa: F401
        except ImportError:
            return  # 没装 psutil 就不采样，输出里显示 "-"，不伪造读数
        super().start()

    def run(self) -> None:
        import psutil

        process = psutil.Process()
        self.peak = process.memory_info().rss
        while not self._stop_event.wait(self.interval):
            self.peak = max(self.peak, process.memory_info().rss)

    def stop(self) -> int:
        if self.is_alive():
            self._stop_event.set()
            self.join(timeout=1.0)
        return self.peak


def _file_bytes_of_row_groups(paths: list[Path], columns: list[str] | None) -> int:
    """这些列在全部 row group 里的压缩体积：衡量「这种写法从盘上解了多少字节」。"""
    import pyarrow.parquet as pq

    total = 0
    for path in paths:
        metadata = pq.ParquetFile(path).metadata
        names = pq.ParquetFile(path).schema_arrow.names
        wanted = {names.index(c) for c in (columns or names) if c in names}
        for group in range(metadata.num_row_groups):
            rg = metadata.row_group(group)
            total += sum(rg.column(i).total_compressed_size for i in wanted)
    return total


class _PeakArrow(threading.Thread):
    """采样 pyarrow 已分配字节的峰值。

    比 RSS 更贴近「数据供给占了多少内存」：RSS 里混着解释器、numpy、码流缓存等噪声，
    而且进程退出前不回收；arrow 分配器只统计 arrow buffer 本身。不需要额外依赖，
    所以即使没装 psutil 也有内存读数。
    """

    def __init__(self, interval: float = 0.01) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.peak = 0
        self._stop_event = threading.Event()

    def run(self) -> None:
        import pyarrow as pa

        self.peak = pa.total_allocated_bytes()
        while not self._stop_event.wait(self.interval):
            self.peak = max(self.peak, pa.total_allocated_bytes())

    def stop(self) -> int:
        self._stop_event.set()
        self.join(timeout=1.0)
        return self.peak


# --------------------------------------------------------------------------- 四种读法


def _run_naive(dataset: Path, *, use_pandas: bool, columns: list[str], batch_frames: int,
               epochs: int, shuffle: bool, seed: int) -> dict:
    """逐集整文件读入再切行区间：模拟「不做任何索引」的常见写法。"""
    from pipeline.supply import TrainingIndex, plan_batches

    index = TrainingIndex.build(dataset)
    # 与 supply 用完全相同的计划：读法不同才可比，顺序不同就没法比
    plans = plan_batches(index, batch_frames=batch_frames, shuffle=shuffle, seed=seed)
    files = {chunk.path: dataset / chunk.path for chunk in index.files}

    rows = 0
    physical = 0
    started = time.perf_counter()
    first_epoch = 0.0
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        for plan in plans:
            for entry in plan.episodes:
                for span in entry.spans:
                    path = files[span.file]
                    if use_pandas:
                        import pandas as pd

                        frame = pd.read_parquet(path)
                        rows += len(frame.iloc[span.offset:span.end])
                        physical += path.stat().st_size
                    else:
                        import pyarrow.parquet as pq

                        table = pq.read_table(path, columns=columns)
                        rows += table.slice(span.offset, span.length).num_rows
                        physical += _file_bytes_of_row_groups([path], columns)
                        del table
        if epoch == 0:
            first_epoch = time.perf_counter() - epoch_start
    return {
        "seconds": time.perf_counter() - started,
        "first_epoch_seconds": first_epoch,
        "frames": rows,
        "physical_bytes": physical,
        "batches": len(plans) * epochs,
    }


def _run_supply(dataset: Path, *, columns: list[str], batch_frames: int, epochs: int,
                workers: int, prefetch: int, cache_row_groups: int,
                shuffle: bool, seed: int) -> dict:
    from pipeline.supply import PrefetchReader, TrainingIndex, plan_batches

    index = TrainingIndex.build(dataset)
    plans = plan_batches(index, batch_frames=batch_frames, shuffle=shuffle, seed=seed)
    reader = PrefetchReader(
        index, columns=columns, workers=workers, prefetch=prefetch,
        cache_row_groups=cache_row_groups,
    )

    rows = 0
    started = time.perf_counter()
    first_epoch = 0.0
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        for batch in reader.iter_batches(plans):
            rows += batch.frames
        if epoch == 0:
            first_epoch = time.perf_counter() - epoch_start
    return {
        "seconds": time.perf_counter() - started,
        "first_epoch_seconds": first_epoch,
        "frames": rows,
        "physical_bytes": reader.total_io.bytes_read,
        "rows_read": reader.total_io.rows_read,
        "row_group_reads": reader.total_io.row_group_reads,
        "cache_hits": reader.total_io.cache_hits,
        "batches": len(plans) * epochs,
    }


def _run_in_memory(dataset: Path, *, columns: list[str], batch_frames: int, epochs: int,
                   shuffle: bool, seed: int) -> dict:
    """全量一次读进内存：内存上限换 IO 下限，作为参照系。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from pipeline.supply import TrainingIndex, plan_batches

    index = TrainingIndex.build(dataset)
    plans = plan_batches(index, batch_frames=batch_frames, shuffle=shuffle, seed=seed)
    tables: dict[str, pa.Table] = {}
    physical = 0
    started = time.perf_counter()
    for chunk in index.files:
        tables[chunk.path] = pq.read_table(dataset / chunk.path, columns=columns)
        physical += _file_bytes_of_row_groups([dataset / chunk.path], columns)
    load_seconds = time.perf_counter() - started

    rows = 0
    for _ in range(epochs):
        for plan in plans:
            for entry in plan.episodes:
                for span in entry.spans:
                    rows += tables[span.file].slice(span.offset, span.length).num_rows
    return {
        "seconds": time.perf_counter() - started,
        "first_epoch_seconds": load_seconds,
        "frames": rows,
        "physical_bytes": physical,
        "batches": len(plans) * epochs,
    }


# --------------------------------------------------------------------------- 子进程/父进程


def _child(args: argparse.Namespace) -> int:
    dataset = Path(args.dataset).expanduser().resolve()
    columns = list(DEFAULT_COLUMNS) if args.columns is None else list(args.columns)
    sampler = _PeakRSS()
    arrow = _PeakArrow()
    sampler.start()
    arrow.start()
    shuffle, seed = bool(args.shuffle), int(args.seed)
    try:
        if args.method == "naive-pandas":
            payload = _run_naive(dataset, use_pandas=True, columns=columns,
                                 batch_frames=args.batch_frames, epochs=args.epochs,
                                 shuffle=shuffle, seed=seed)
        elif args.method == "naive-pyarrow":
            payload = _run_naive(dataset, use_pandas=False, columns=columns,
                                 batch_frames=args.batch_frames, epochs=args.epochs,
                                 shuffle=shuffle, seed=seed)
        elif args.method == "supply":
            payload = _run_supply(dataset, columns=columns, batch_frames=args.batch_frames,
                                  epochs=args.epochs, workers=args.workers,
                                  prefetch=args.prefetch,
                                  cache_row_groups=args.cache_row_groups,
                                  shuffle=shuffle, seed=seed)
        elif args.method == "in-memory":
            payload = _run_in_memory(dataset, columns=columns,
                                     batch_frames=args.batch_frames, epochs=args.epochs,
                                     shuffle=shuffle, seed=seed)
        else:
            raise SystemExit(f"未知方法 {args.method}")
    finally:
        peak = sampler.stop()
        arrow_peak = arrow.stop()
    payload["method"] = args.method
    payload["peak_mb"] = round(peak / (1024 * 1024), 1)
    payload["arrow_mb"] = round(arrow_peak / (1024 * 1024), 1)
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def _run_parent(args: argparse.Namespace) -> int:
    dataset = Path(args.dataset).expanduser().resolve()
    if not (dataset / "meta" / "info.json").is_file():
        raise SystemExit(f"{dataset} 不是 LeRobot 数据集（缺 meta/info.json）")

    print(f"[bench] 数据集 {dataset}")
    print(f"[bench] batch_frames={args.batch_frames} epochs={args.epochs} "
          f"shuffle={args.shuffle} seed={args.seed} "
          f"prefetch={args.prefetch} workers={args.workers} "
          f"cache_row_groups={args.cache_row_groups}\n")

    results: list[dict] = []
    for method in METHODS:
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--child", "--method", method,
            "--dataset", str(dataset),
            "--batch-frames", str(args.batch_frames),
            "--epochs", str(args.epochs),
            "--workers", str(args.workers),
            "--prefetch", str(args.prefetch),
            "--cache-row-groups", str(args.cache_row_groups),
            "--seed", str(args.seed),
            "--shuffle" if args.shuffle else "--no-shuffle",
        ]
        if args.columns:
            command += ["--columns", *args.columns]
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
        payload = None
        for line in reversed(completed.stdout.splitlines()):
            if line.strip().startswith("{"):
                try:
                    payload = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
        if payload is None or completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip().splitlines()
            results.append({"method": method, "error": detail[-1] if detail else "无输出"})
        else:
            results.append(payload)

    print(_table(results))
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n[out] 原始结果已写出 {args.json_out}")
    return 0


def _row(result: dict) -> dict[str, str]:
    if "error" in result:
        return {"method": result["method"], "seconds": "-", "frames/s": "-", "first_epoch": "-",
                "arrow_mb": "-", "peak_mb": "-", "physical_mb": "-", "amplification": "-"}
    frames = result["frames"]
    seconds = result["seconds"] or 1e-9
    physical = result["physical_bytes"] / (1024 * 1024)
    rows_read = result.get("rows_read", frames)
    return {
        "method": result["method"],
        "seconds": f"{result['seconds']:.3f}",
        "frames/s": f"{frames / seconds:,.0f}",
        "first_epoch": f"{result['first_epoch_seconds']:.3f}",
        "arrow_mb": f"{result['arrow_mb']:.1f}",
        "peak_mb": f"{result['peak_mb']:.1f}" if result.get("peak_mb") else "-",
        "physical_mb": f"{physical:.1f}",
        "amplification": f"{rows_read / frames:.2f}" if frames else "-",
    }


def _table(results: list[dict]) -> str:
    rows = [_row(result) for result in results]
    headers = ["method", "seconds", "frames/s", "first_epoch", "arrow_mb",
               "peak_mb", "physical_mb", "amplification"]
    widths = {h: max(len(h), *(len(str(row[h])) for row in rows)) for h in headers}
    line = "  ".join(str(h).ljust(widths[h]) for h in headers)
    body = ["  ".join(str(row[h]).ljust(widths[h]) for h in headers) for row in rows]
    note = ("amplification = 读入行数 / 交付行数；physical_mb = 实际解压的列字节；"
            "arrow_mb = pyarrow 分配器峰值（真实供给内存）")
    return "\n".join([line, "-" * len(line), *body, "", note])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="训练侧供给吞吐基准（四种读法对比）")
    parser.add_argument("--dataset", default="outputs/cleaned_dataset", help="数据集根目录")
    parser.add_argument("--columns", nargs="*", default=None,
                        help=f"只读这些列（默认 {DEFAULT_COLUMNS}）")
    parser.add_argument("--batch-frames", type=int, default=1024, help="每批帧预算")
    parser.add_argument("--epochs", type=int, default=2, help="跑几个 epoch（第二个起考缓存）")
    parser.add_argument("--workers", type=int, default=4, help="supply 的预取线程数")
    parser.add_argument("--prefetch", type=int, default=4, help="supply 的在途批数")
    parser.add_argument("--cache-row-groups", type=int, default=64,
                        help="supply 的行组缓存个数；调到 ≥ 分片数可让第二个 epoch 全命中")
    parser.add_argument("--seed", type=int, default=0, help="组批随机源（四种读法共用）")
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True,
                        help="乱序读取（默认开，贴近真实训练；--no-shuffle 走顺序读）")
    parser.add_argument("--json-out", default=None, help="把原始结果写成 JSON")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--method", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    return _child(args) if args.child else _run_parent(args)


if __name__ == "__main__":  # pragma: no cover - 基准入口
    sys.exit(main())
