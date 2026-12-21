#!/usr/bin/env python3
"""规模压测：证明质检的流式扫描内存不随数据集体量增长。

做法：把 data/stress 里的 parquet 用硬链接放大到 N 倍（不额外占磁盘），
在独立子进程里只扫质检真正需要的列，采样峰值 RSS 与吞吐，画一条
「体量 ↑、内存持平」的曲线。

    python tools/benchmark_scale.py --source data/stress --scale 1 2 4 8
    python tools/benchmark_scale.py --source data/stress --target-gb 100 --json-out reports/scale.json

注意口径：
- 只扫 QC_COLS（state/action/timestamp/frame_index/episode_index/index/task_index），
  不读图像列；真实质检路径同样跳过图像，这里与线上一致。
- 硬链接共享 inode，放大的是「扫描的文件数与行数」，不是磁盘占用；
  对「内存是否随体量增长」这个问题，这与复制一份真实数据等价。
- 它证明的是内存与吞吐的缩放律，不证明更大数据集会冒出新缺陷类型——
  后者是数据多样性问题，不是规模问题。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

QC_COLS = [
    "observation.state", "action", "timestamp", "frame_index",
    "episode_index", "index", "task_index",
]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


class _PeakRSS(threading.Thread):
    def __init__(self, interval: float = 0.01) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.peak = 0
        self._stop_event = threading.Event()

    def start(self) -> None:
        try:
            import psutil  # noqa: F401
        except ImportError as exc:
            raise SystemExit("需要 psutil：pip install psutil") from exc
        super().start()

    def run(self) -> None:
        import psutil

        proc = psutil.Process()
        self.peak = proc.memory_info().rss
        while not self._stop_event.wait(self.interval):
            self.peak = max(self.peak, proc.memory_info().rss)

    def stop(self) -> int:
        self._stop_event.set()
        self.join(timeout=1.0)
        return self.peak


def scan_child(files_json: str, batch_size: int) -> dict:
    import pyarrow.parquet as pq

    files = [Path(p) for p in json.loads(files_json)]
    baseline = _PeakRSS()
    baseline.start()
    time.sleep(0.05)
    base_rss = baseline.peak

    sampler = _PeakRSS()
    sampler.start()
    rows = 0
    started = time.perf_counter()
    try:
        for path in files:
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=batch_size, columns=QC_COLS):
                rows += batch.num_rows
    finally:
        elapsed = time.perf_counter() - started
        peak_rss = sampler.stop()
        baseline.stop()

    total_bytes = sum(p.stat().st_size for p in files)
    return {
        "files": len(files),
        "rows": rows,
        "seconds": elapsed,
        "bytes": total_bytes,
        "baseline_mb": base_rss / (1024 * 1024),
        "peak_mb": peak_rss / (1024 * 1024),
        "delta_mb": max(0.0, (peak_rss - base_rss) / (1024 * 1024)),
    }


def _run_child(args: argparse.Namespace) -> int:
    if args.files_manifest:
        files_json = Path(args.files_manifest).read_text(encoding="utf-8")
    else:
        files_json = args.files_json or "[]"
    payload = scan_child(files_json, args.batch_size)
    print(json.dumps(payload))
    return 0


def collect_sources(source: Path) -> list[Path]:
    files = [p for p in source.rglob("*.parquet") if p.is_file()]
    if not files:
        raise SystemExit(f"{source} 下没有 parquet")
    return sorted(files, key=lambda p: p.stat().st_size, reverse=True)


def make_links(sources: list[Path], times: int, workdir: Path) -> list[Path]:
    links: list[Path] = []
    seq = 0
    for _ in range(times):
        for src in sources:
            dst = workdir / f"p{seq:06d}_{src.name}"
            os.link(src, dst)
            links.append(dst)
            seq += 1
    return links


def run_point(sources: list[Path], times: int, batch_size: int) -> dict:
    outdir = repo_root() / "outputs"
    outdir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=outdir) as tmp:
        links = make_links(sources, times, Path(tmp))
        # 文件路径经文件传递，不进命令行：8x 时 1472 条路径会超 Windows 命令行长度上限
        manifest = Path(tmp) / "files.json"
        manifest.write_text(json.dumps([str(p) for p in links]), encoding="utf-8")
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--files-manifest", str(manifest),
            "--batch-size", str(batch_size), "--child-json",
        ]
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
            raise SystemExit(f"子进程失败：{(completed.stderr or completed.stdout).strip()[-500:]}")
        payload["scale"] = times
        return payload


def print_table(points: list[dict]) -> None:
    header = (
        f"{'scale':>6} {'size(GB)':>9} {'files':>7} {'rows':>10} "
        f"{'sec':>8} {'MB/s':>8} {'peak(MB)':>9} {'delta(MB)':>10}"
    )
    print("\n" + header)
    print("-" * len(header))
    baseline_delta = points[0]["delta_mb"] if points else 0.0
    for p in points:
        gb = p["bytes"] / (1024 ** 3)
        speed = p["bytes"] / (1024 ** 2) / p["seconds"] if p["seconds"] > 0 else 0
        ratio = p["delta_mb"] / baseline_delta if baseline_delta > 0 else 0
        print(
            f"{p['scale']:>6} {gb:>9.1f} {p['files']:>7} {p['rows']:>10,} "
            f"{p['seconds']:>8.1f} {speed:>8.0f} {p['peak_mb']:>9.0f} "
            f"{p['delta_mb']:>7.0f}({ratio:.2f}x)"
        )
    print("\ndelta = 峰值 RSS − import 后基线。括号为相对最小体量的倍数；接近 1.0x 即内存不随体量增长。")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="规模压测：流式扫描的内存缩放曲线")
    ap.add_argument("--source", default="data/stress", help="源 parquet 目录")
    ap.add_argument("--scale", nargs="+", type=int, default=None, help="放大倍数列表，如 1 2 4 8")
    ap.add_argument("--target-gb", type=float, default=None, help="目标体量(GB)，自动推算放大倍数")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--files-manifest", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--files-json", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--child-json", action="store_true", help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.child_json:
        return _run_child(args)

    source = Path(args.source)
    if not source.is_absolute():
        source = repo_root() / source
    files = collect_sources(source)
    src_bytes = sum(p.stat().st_size for p in files)

    if args.target_gb:
        scale = max(1, round(args.target_gb * 1024 ** 3 / src_bytes))
        scales = [1, scale]
    elif args.scale:
        scales = sorted(set(args.scale))
    else:
        scales = [1, 2, 4, 8]

    print(f"[scale] 源：{len(files)} 个 parquet / {src_bytes / 1024**3:.2f} GB（硬链接放大，不占额外磁盘）")
    print(f"[scale] 体量档位：{scales}；只扫 {len(QC_COLS)} 个质检列，batch={args.batch_size}")
    points = [run_point(files, s, args.batch_size) for s in scales]
    print_table(points)

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "source": str(source), "source_bytes": src_bytes,
            "source_files": len(files), "qc_cols": QC_COLS,
            "batch_size": args.batch_size, "points": points,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[out] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
