# -*- coding: utf-8 -*-
"""从真实质检报告里分层抽 100 条报警，用原始数据独立复算裁决。

为什么需要这个脚本：规则召回率有注入基准兜底，但**精确率没有真值集**。
本脚本不猜「应该报什么」，只回答两件事：

1. 这条报警在原始 parquet / videos / meta 上能不能复现（结构类直接可判）；
2. 复现出来的数值属于哪种形态——合法角度卷绕、真实高速动作、还是单帧尖峰。

原则：
- 不 import 规则代码，避免用同一套实现自证；
- 报告里的 `frame` 语义在不同规则间不一致，按「±2 行内匹配报告 Δ」定位，不假定偏移；
- 输出逐条 CSV，任何人可以复查；语义类明确标成待人工，不混入精确率。

用法：``python -m evaluation.alarm_precision``（在仓库根目录执行）。
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SEED = 20261220
SAMPLE_SIZE = 100

# (报告路径, 简称) —— 只选真实数据，排除注入缺陷集与 demo
CANDIDATES = [
    ("outputs/qa_chingmu_classical_dance/quality_report.json", "chingmu_dance"),
    ("outputs/qa_engineai_pm01/run_full_v3/quality_report.json", "pm01_dance"),
    ("outputs/libero_rerun_2026-12-02/quality_report.json", "libero"),
    ("outputs/verify_kuavo4_full/quality_report.json", "kuavo4"),
    ("outputs/qa_gym_xarm_pointcloud/quality_report.json", "xarm_pc"),
    ("outputs/badcase_audit/droid_100/quality_report.json", "droid_100"),
    ("outputs/badcase_audit/pusht/quality_report.json", "pusht"),
]


def wilson(k: int, n: int) -> tuple[float, float]:
    """Wilson 95% 置信区间，小样本比正态近似可靠。"""
    if n == 0:
        return (0.0, 1.0)
    z = 1.96
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load_alarms(candidates: list[tuple[str, str]] | None = None) -> list[dict]:
    alarms: list[dict] = []
    for report_path, tag in (candidates or CANDIDATES):
        data = json.load(open(report_path, encoding="utf-8"))
        dataset_path = str((data.get("dataset") or {}).get("path"))
        thresholds = data.get("resolved_thresholds") or {}
        for ep in data.get("invalid_episode_details") or []:
            index = ep.get("episode_index")
            details = ep.get("details") or {}
            for reason in ep.get("reasons") or []:
                detail = details.get(reason) or {}
                alarms.append({
                    "report": report_path,
                    "dataset_tag": tag,
                    "dataset_path": dataset_path,
                    "episode": index,
                    "code": reason,
                    "detail": detail,
                    "thresholds": thresholds,
                    "disposition": ep.get("disposition"),
                })
    return alarms


def stratified_sample(alarms: list[dict], size: int = SAMPLE_SIZE) -> list[dict]:
    """按 code 分层：稀有类保底 2 条，其余按比例，总数固定为 size。"""
    rng = random.Random(SEED)
    by_code: dict[str, list[dict]] = {}
    for alarm in alarms:
        by_code.setdefault(alarm["code"], []).append(alarm)
    if size >= len(alarms):
        picked = list(alarms)
        rng.shuffle(picked)
        return picked
    total = len(alarms)
    codes = sorted(by_code, key=lambda c: -len(by_code[c]))
    quota = {code: min(len(by_code[code]),
                       max(2, math.floor(size * len(by_code[code]) / total)))
             for code in codes}
    while sum(quota.values()) > size:
        code = max((c for c in codes if quota[c] > 2), key=lambda c: quota[c])
        quota[code] -= 1
    while sum(quota.values()) < size:
        code = max((c for c in codes if quota[c] < len(by_code[c])),
                   key=lambda c: len(by_code[c]) - quota[c])
        quota[code] += 1
    picked = []
    for code, count in quota.items():
        picked.extend(rng.sample(by_code[code], count))
    rng.shuffle(picked)
    return picked


def read_episode(dataset_path: Path, episode: int, columns: list[str]):
    data_dir = dataset_path / "data"
    direct = sorted(data_dir.rglob(f"episode_{episode:06d}.parquet"))
    if direct:
        return pq.read_table(direct[0], columns=columns).to_pydict()
    for file in sorted(data_dir.rglob("*.parquet")):
        table = pq.read_table(file, columns=columns + ["episode_index"],
                              filters=[("episode_index", "==", episode)])
        if table.num_rows:
            return table.to_pydict()
    return None


def to_matrix(values) -> np.ndarray:
    return np.asarray([np.asarray(row, dtype=np.float64) for row in values])


def episode_length(dataset_path: Path, episode: int) -> int | None:
    data_dir = dataset_path / "data"
    direct = sorted(data_dir.rglob(f"episode_{episode:06d}.parquet"))
    if direct:
        return pq.ParquetFile(direct[0]).metadata.num_rows
    for file in sorted(data_dir.rglob("*.parquet")):
        table = pq.read_table(file, columns=["episode_index"],
                              filters=[("episode_index", "==", episode)])
        if table.num_rows:
            return table.num_rows
    return None


def expected_cameras(dataset_path: Path) -> list[str]:
    info = dataset_path / "meta" / "info.json"
    if not info.is_file():
        return []
    data = json.loads(info.read_text(encoding="utf-8"))
    return [k for k in (data.get("features") or {}) if k.startswith("observation.images")]


def present_cameras(dataset_path: Path, episode: int) -> set[str]:
    """该集实际存在的相机目录名（videos/chunk-*/<相机>/episode_xxxxxx.mp4）。"""
    found: set[str] = set()
    pattern = f"*{episode:06d}*.mp4"
    for hit in (dataset_path / "videos").rglob(pattern):
        found.add(hit.parent.name)
    return found


def meta_episode_row(dataset_path: Path, episode: int) -> dict | None:
    """兼容 v2.1（meta/episodes.jsonl）与 v3.0（meta/episodes/*.parquet）。"""
    jsonl = dataset_path / "meta" / "episodes.jsonl"
    if jsonl.is_file():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("episode_index") == episode:
                    return row
        return None
    episodes_dir = dataset_path / "meta" / "episodes"
    if episodes_dir.is_dir():
        for file in sorted(episodes_dir.rglob("*.parquet")):
            table = pq.read_table(file, filters=[("episode_index", "==", episode)])
            if table.num_rows:
                return table.to_pylist()[0]
    return None


def meta_length(dataset_path: Path, episode: int) -> int | None:
    row = meta_episode_row(dataset_path, episode)
    return None if row is None else row.get("length")


def meta_task(dataset_path: Path, episode: int) -> str | None:
    """返回该集的任务文本；None 表示 meta 里根本找不到这一集。"""
    row = meta_episode_row(dataset_path, episode)
    if row is None:
        return None
    tasks = row.get("tasks") or []
    if tasks:
        return str(tasks[0])
    # v2.1 可能只存 task_index，需要回查 tasks.jsonl
    index = row.get("task_index")
    table = dataset_path / "meta" / "tasks.jsonl"
    if index is not None and table.is_file():
        for line in table.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                if item.get("task_index") == index:
                    return str(item.get("task", ""))
    return ""


def find_delta(matrix: np.ndarray, frame: int, dim: int,
               reported: float | None) -> tuple[float, int]:
    """在报告帧附近的 ±2 行内找与报告 Δ 最接近的那次跳变。

    不同规则的 `frame` 语义并不统一（wrap 记跳变后行、jump 记跳变前行），
    审计脚本不能假定某一种；按数值匹配最稳。
    """
    best_delta, best_row = 0.0, frame
    best_err = float("inf")
    for row in range(max(1, frame - 2), min(matrix.shape[0], frame + 3)):
        delta = abs(float(matrix[row, dim] - matrix[row - 1, dim]))
        if reported is None:
            if delta > best_delta:
                best_delta, best_row = delta, row
        else:
            err = abs(delta - reported)
            if err < best_err:
                best_err, best_delta, best_row = err, delta, row
    return best_delta, best_row


def adjudicate(alarm: dict) -> dict:
    code = alarm["code"]
    root = Path(alarm["dataset_path"])
    episode = alarm["episode"]
    detail = alarm["detail"] or {}
    verdict, reason = "NEEDS_HUMAN", ""

    if code == "video_missing":
        expected = expected_cameras(root)
        present = present_cameras(root, episode)
        missing = [cam for cam in expected if cam not in present]
        verdict = "TRUE" if missing else "FALSE"
        reason = (f"信息里声明 {len(expected)} 路相机，实际缺 {len(missing)} 路："
                  f"{', '.join(missing) or '无'}" if expected
                  else "info.json 里没有视频特征声明")

    elif code == "missing_task":
        task = meta_task(root, episode)
        if task is None:
            verdict, reason = "TRUE", "meta 里没有该集记录，任务无从谈起"
        elif not str(task).strip():
            verdict, reason = "TRUE", "该集的 tasks 为空"
        else:
            verdict, reason = "FALSE", f"meta 里任务为 {task!r}，不是空"

    elif code == "static_episode":
        table = read_episode(root, episode, ["action"])
        if table is None:
            verdict, reason = "NEEDS_HUMAN", "读不到 parquet"
        else:
            action = to_matrix(table["action"])
            spread = float(np.nanmax(np.nanstd(action, axis=0))) if action.size else 0.0
            verdict = "TRUE" if spread < 1e-9 else "FALSE"
            reason = f"action 各维标准差最大值 {spread:.3e}"

    elif code == "frame_count_abnormal":
        rows = episode_length(root, episode)
        declared = meta_length(root, episode)
        if rows is None:
            verdict, reason = "NEEDS_HUMAN", "读不到 parquet"
        elif declared is not None and rows != declared:
            verdict, reason = "TRUE", f"parquet 实际 {rows} 行 != meta 声明 {declared}"
        else:
            verdict, reason = "NEEDS_HUMAN", f"行数 {rows} 与 meta 一致，异常来自长度分布判断，需人看"

    elif code == "state_wrap":
        table = read_episode(root, episode, ["observation.state"])
        examples = detail.get("examples") or []
        if table is None or not examples:
            verdict, reason = "NEEDS_HUMAN", "缺少帧/维定位或读不到数据"
        else:
            frame, dim = examples[0].get("frame"), examples[0].get("dim")
            reported = float(examples[0].get("delta"))
            state = to_matrix(table["observation.state"])
            delta, row = find_delta(state, frame, dim, reported)
            prev_value = float(state[row - 1, dim])
            next_value = float(state[row, dim])
            # 独立定义，不照抄规则的 2π 容差：两端都落在 [-π,π] 内却单步跨过 π，
            # 只能是表示层卷绕（该区间里任意两点若 |Δ|>π，必然跨了分支切割）
            inside = all(-math.pi - 0.01 <= v <= math.pi + 0.01
                         for v in (prev_value, next_value))
            ok = inside and delta > math.pi
            verdict = "TRUE" if ok else "FALSE"
            reason = (f"第 {row} 行第 {dim} 维 {prev_value:.3f}→{next_value:.3f}，"
                      f"Δ={delta:.4f}；两端在 [-π,π] 内且跨过 π"
                      if ok else
                      f"第 {row} 行第 {dim} 维 Δ={delta:.4f}，两端 "
                      f"{prev_value:.3f}/{next_value:.3f}，不构成表示卷绕")

    elif code in ("state_jump", "action_jump"):
        column = "observation.state" if code == "state_jump" else "action"
        table = read_episode(root, episode, [column])
        examples = detail.get("examples") or []
        candidates = []
        if detail.get("worst_frame") is not None and detail.get("worst_dim") is not None:
            candidates.append((detail["worst_frame"], detail["worst_dim"],
                               detail.get("max_delta")))
        for ex in examples:
            candidates.append((ex.get("frame"), ex.get("dim"), ex.get("delta")))
        candidates = [(f, d, float(v)) for f, d, v in candidates
                      if f is not None and d is not None and v is not None]
        if table is None or not candidates:
            verdict, reason = "NEEDS_HUMAN", "缺少帧/维定位或读不到数据"
        else:
            matrix = to_matrix(table[column])
            # 一个 episode 可能同时有卷绕和真尖峰；按「任一条证据成立即算真报」裁决，
            # 优先级：真尖峰 > 真实高速动作 > 卷绕重复 > 复算不上
            rank_names = {0: "TRUE_SPIKE", 1: "FALSE_FAST_MOTION", 2: "FALSE_WRAP", 3: "FALSE"}
            best_rank, best_reason = 3, "报告的帧/维组合都复算不上"
            for frame, dim, reported in candidates:
                if dim >= matrix.shape[1]:
                    continue
                delta, row = find_delta(matrix, frame, dim, reported)
                used = detail.get("thresholds_used") or []
                threshold = float(used[dim]) if len(used) > dim else None
                tolerance = max(1e-3, reported * 0.01)
                prev_value = float(matrix[row - 1, dim])
                next_value = float(matrix[row, dim])
                inside = all(-math.pi - 0.01 <= v <= math.pi + 0.01
                             for v in (prev_value, next_value))
                wrapped = inside and delta > math.pi and abs(delta - 2 * math.pi) < 0.40
                nxt = (abs(float(matrix[row + 1, dim] - matrix[row, dim]))
                       if row + 1 < matrix.shape[0] else 0.0)
                sustained = threshold is not None and nxt >= threshold * 0.5
                if wrapped:
                    rank, text = 2, (f"Δ={delta:.4f}≈2π，两端 {prev_value:.3f}/{next_value:.3f} "
                                     "在 [-π,π] 内，属合法卷绕（与 state_wrap 重复）")
                elif abs(delta - reported) > tolerance:
                    rank, text = 3, (f"复算 Δ={delta:.4f}，与报告 Δ={reported:.4f} 差 "
                                     f"{abs(delta - reported):.4f}")
                elif sustained:
                    rank, text = 1, (f"Δ={delta:.4f}（第 {row} 行）后一帧仍同向位移 {nxt:.4f}，"
                                     "是真实高速动作，不是缺陷")
                else:
                    rank, text = 0, (f"Δ={delta:.4f}（第 {row} 行）单帧尖峰、下一帧回落，"
                                     "疑为追踪丢失/重置")
                if rank < best_rank:
                    best_rank, best_reason = rank, text
            verdict, reason = rank_names[best_rank], best_reason
    else:
        reason = "该规则未纳入自动裁决"

    return {"verdict": verdict, "reason": reason}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="报警精确率：分层抽样或全量裁决")
    parser.add_argument("--all", action="store_true", help="不做抽样，全量裁决全部报警")
    parser.add_argument("--size", type=int, default=SAMPLE_SIZE, help="抽样条数（默认 100）")
    parser.add_argument("--out", default=None, help="CSV 输出路径")
    parser.add_argument("--report", action="append", metavar="TAG=PATH",
                        help="只审计指定报告，可重复；TAG=PATH 形式")
    args = parser.parse_args(argv)

    candidates = None
    if args.report:
        pairs = [item.split("=", 1) for item in args.report]
        candidates = [(path, tag) for tag, path in pairs]
    alarms = load_alarms(candidates)
    picked = stratified_sample(alarms, len(alarms) if args.all else args.size)
    rows = []
    for alarm in picked:
        result = adjudicate(alarm)
        rows.append({**{k: alarm[k] for k in
                        ("dataset_tag", "episode", "code", "report", "disposition")},
                     "verdict": result["verdict"], "reason": result["reason"]})
        print(f"{alarm['dataset_tag']:<14} ep{alarm['episode']:<5} {alarm['code']:<20} "
              f"{result['verdict']:<18} {result['reason']}")

    by_code: dict[str, list[dict]] = {}
    for row in rows:
        by_code.setdefault(row["code"], []).append(row)
    print("\n=== 分层结果 ===")
    for code, items in sorted(by_code.items(), key=lambda kv: -len(kv[1])):
        counts = {}
        for item in items:
            counts[item["verdict"]] = counts.get(item["verdict"], 0) + 1
        population = sum(1 for a in alarms if a["code"] == code)
        print(f"{code:<20} 样本 {len(items):>3} / 总体 {population:>4}  {counts}")

    out = Path(args.out or ("reports/alarm_precision_census_20261220.csv" if args.all
                            else "reports/alarm_precision_20261220.csv"))
    out.parent.mkdir(exist_ok=True)
    import csv
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n逐条结果 -> {out}")


if __name__ == "__main__":
    main()
