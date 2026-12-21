# Copyright (c) 2026 wuliangzhong
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""单帧突跳规则族：action_jump / state_jump 及其共享的尖峰核验。"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np

from ...config import cfg_get
from ..context import scale_frames
from ._common import _quaternion_dim_mask
from ..types import EpisodeResult


class _SpikeScan(NamedTuple):
    """spike 核验的公共中间结果；两条规则各自决定证据字段与严重度。"""

    deltas: np.ndarray
    dim: int
    thr: np.ndarray
    discrete_dims: np.ndarray
    spike_ratio: float
    window: int
    kept: list
    sign_flips: int
    smooth_ignored: int
    #: 连续 ≥3 个超阈 Δ 的包络段数（整段跳过，不参与尖峰核验）
    envelope_runs: int
    #: 长度恰为 2 且「异号往返」的脉冲段中出现命中的个数
    paired_spike: int
    #: 命中的脉冲物理帧（同一脉冲的 up/down 两个 diff 去重为一个帧）
    spike_frames: list
    #: 按维拆分的脉冲物理帧（供 stats_pollution 精确剔除）
    spike_frames_by_dim: dict[int, list[int]]
    #: 每个命中的 ref 来源（local/global），供调用方按需汇总
    hit_sources: dict[tuple[int, int], str]
    global_hits: int
    local_hits: int


#: 「往返」判据：两段有符号 Δ 的净位移不超过单段幅值的 20%
_PULSE_NET_RATIO = 0.2


def _pulse_shaped(run: np.ndarray, arr: np.ndarray, d: int) -> bool:
    """长度 2 的 run 是否为脉冲（出去再回来）而非快速斜坡。

    同号 2-diff（如 pusht 的连续加速帧）净位移约为单段幅值之和，是正常运动，
    不能借全局 median（运动尺度而非噪声底）兜底判成尖峰。
    """
    if run.size != 2:
        return False
    f0, f1 = int(run[0]), int(run[1])
    if f1 != f0 + 1 or f0 + 2 >= arr.shape[0]:
        return False
    d0 = float(arr[f0 + 1, d] - arr[f0, d])
    d1 = float(arr[f0 + 2, d] - arr[f0 + 1, d])
    if not (np.isfinite(d0) and np.isfinite(d1)) or d0 == 0.0 or d1 == 0.0:
        return False
    if np.sign(d0) == np.sign(d1):
        return False
    return abs(d0 + d1) <= _PULSE_NET_RATIO * max(abs(d0), abs(d1))


def _scan_spikes(
    arr: np.ndarray,
    thresholds: list[float],
    config: dict[str, Any],
    *,
    prefix: str,
    min_frames: int,
    fps: float | None = None,
    dim_names: list[str] | None = None,
    diff_ref: list[float] | None = None,
) -> _SpikeScan | None:
    """check_action_jump / check_state_jump 的公共核验（提取自两份重复实现）。

    判据分四步：超阈值（必要条件）→ 离散维豁免 / 四元数取反豁免 →
    连续 run 分组（≥3 视为运动包络整体跳过）→ 相对邻域突跳核验。
    邻域 ref 计算时剔除其他超阈 Δ：成对尖峰（脉冲的 up/down 两个 diff）互为
    对方的邻域，会把中位数抬到 ~脉冲幅值的一半，spike_ratio=3 判不过而双双漏检
    （tokyo fps=5 实测 4 个 ±2π 脉冲全部漏报）。剔除后剩余邻居 <2 时，只有
    异号往返的脉冲段才回退全局逐维 median(|Δ|)（ctx 提供，来源口径见
    resolved_thresholds.diff_ref）；同号 2-diff 是快速斜坡，不借全局回退兜底。
    flip 参数刻意沿用 action_jump.*（state_jump 历史上就复用同一组标定）。
    min_frames / 配置前缀由调用方决定，本函数不做任何严重度判断。
    """
    if arr.shape[0] < min_frames or not thresholds:
        return None
    deltas = np.abs(np.diff(arr, axis=0))
    deltas = np.nan_to_num(deltas, nan=0.0, posinf=np.inf)
    dim = min(deltas.shape[1], len(thresholds))
    thr = np.asarray(thresholds[:dim], dtype=float)
    # 夹爪等二值/离散维的「开合」本身就是 ±2 的跳变，属正常控制指令，不能按连续维阈值判异常
    discrete_max = int(cfg_get(config, f"{prefix}.discrete_max_unique", 3))
    nunique = np.array([
        len(np.unique(arr[np.isfinite(arr[:, d]), d])) if np.isfinite(arr[:, d]).any() else 0
        for d in range(dim)
    ])
    discrete_dims = np.where(nunique <= discrete_max)[0]
    if discrete_dims.size:
        deltas[:, discrete_dims] = 0.0
    over = deltas[:, :dim] > thr
    if not over.any():
        return None
    frames, dims = np.where(over)
    spike_ratio = float(cfg_get(config, f"{prefix}.spike_ratio", 3.0))
    # spike_window 按 30Hz 标定（默认 3 帧≈0.1s），高帧率下需按 fps 折算，
    # 否则 120Hz 的邻域过短，正常的连续加减速会被误判成单帧尖峰。
    window = scale_frames(int(cfg_get(config, f"{prefix}.spike_window", 3)), config, fps)
    # 四元数 q 与 -q 表示同一姿态：整体取反会让 4 个分量在同一帧同时出现 ~2|x| 的跳变。
    # 这是表示等价而非数据缺陷（120Hz 光捕数据里很常见），需要逐帧成组识别后排除；
    # 只翻转单个维度的仍按真实跳变处理。
    flip_tol = float(cfg_get(config, "action_jump.sign_flip_tol", 0.25))
    flip_min_dims = int(cfg_get(config, "action_jump.sign_flip_min_dims", 2))
    head, tail = arr[:-1, :dim], arr[1:, :dim]
    finite = np.isfinite(head) & np.isfinite(tail)
    with np.errstate(invalid="ignore"):
        step = np.abs(tail - head)
        residual = np.abs(head + tail)
        # 跳变量主要由「正负号反了」贡献：残差 |x_t + x_{t-1}| 远小于步长 |x_t - x_{t-1}|
        mirror = (residual <= flip_tol * step) & (step > 0)
    mirror &= finite
    # 只在四元数维度内识别整体取反：元数据可用时非四元数维度的符号变化
    # 属于真实跳变，不能借「多维同时翻转」蒙混过关；元数据缺失才退回数值启发式。
    quat_mask = _quaternion_dim_mask(dim_names, dim)
    if quat_mask is not None:
        mirror &= quat_mask[None, :]
    # 只有同一帧上「多个维同时镜像翻转」才算四元数整体取反，单维翻转仍按真实跳变处理
    flip_mask = mirror & (mirror.sum(axis=1, keepdims=True) >= flip_min_dims)

    # 四元数取反先行剔除（保号：flip 的记账口径与提取前一致），剩下的超阈 Δ
    # 按维分组为连续 run——run≥3 是连续加速/减速的运动包络，整体跳过；
    # run≤2 才是尖峰候选（成对脉冲即长度 2 的 run）。
    sign_flips = int(flip_mask[frames, dims].sum())
    candidate_set = {(int(f), int(d)) for f, d in zip(frames.tolist(), dims.tolist())
                     if not flip_mask[f, d]}
    envelope_runs = 0
    for d in range(dim):
        fs = sorted(f for f, dd in candidate_set if dd == d)
        if len(fs) < 3:
            continue
        splits = np.where(np.diff(fs) != 1)[0] + 1
        for run in np.split(np.asarray(fs), splits):
            if run.size >= 3:
                envelope_runs += 1
                for f in run:
                    candidate_set.discard((int(f), int(d)))

    kept: list = []
    global_hits = 0
    local_hits = 0
    paired_spike = 0
    spike_frames: list = []
    spike_frames_by_dim: dict[int, list[int]] = {}
    hit_sources: dict[tuple[int, int], str] = {}
    # 按维重走候选（保持 run 与命中的对应关系）
    for d in range(dim):
        fs = sorted(f for f, dd in candidate_set if dd == d)
        if not fs:
            continue
        splits = np.where(np.diff(fs) != 1)[0] + 1
        for run in np.split(np.asarray(fs), splits):
            pulse_run = _pulse_shaped(run, arr, d)
            hits_in_run = 0
            for f in run.tolist():
                lo, hi = max(0, f - window), min(deltas.shape[0], f + window + 1)
                neighbours = np.delete(deltas[lo:hi, d], f - lo)
                neighbours = neighbours[np.isfinite(neighbours)]
                # 剔除邻域里的其他超阈 Δ：成对尖峰会互相把对方抬成「邻域中位数」
                if thr.size:
                    neighbours = neighbours[neighbours <= thr[d]]
                ref_source = "local"
                if neighbours.size >= 2:
                    ref = float(np.median(neighbours))
                elif run.size == 2 and not pulse_run:
                    # 同号 2-diff 是快速斜坡（出去不回来），剔除同伴后已无干净邻域，
                    # 而此时回退全局 median（运动尺度）会把正常加速判成尖峰 → 不命中
                    continue
                else:
                    # 剩余邻居不足（fps 低时窗口塌缩，成对脉冲剔除后只剩 0~1 个）：
                    # 只有异号往返的脉冲才允许回退全局逐维 median(|Δ|)；
                    # 孤立单帧尖峰（run 长度 1）维持旧语义，无全局统计时 ref=0。
                    g = float(diff_ref[d]) if diff_ref and d < len(diff_ref) else 0.0
                    ref = float(g)
                    ref_source = "global"
                if ref <= 0 or deltas[f, d] >= spike_ratio * ref:
                    kept.append((f, d))
                    hit_sources[(f, d)] = ref_source
                    hits_in_run += 1
                    if ref_source == "global":
                        global_hits += 1
                    else:
                        local_hits += 1
            if hits_in_run:
                if pulse_run:
                    paired_spike += 1
                # 脉冲物理帧：run 覆盖 diff i..j → 候选帧 i+1..j+1，取 |值| 最大者
                lo_f, hi_f = int(run[0]) + 1, min(int(run[-1]) + 2, arr.shape[0])
                vals = np.abs(arr[lo_f:hi_f, d])
                if vals.size:
                    frame = int(lo_f + int(np.argmax(vals)))
                    spike_frames.append(frame)
                    spike_frames_by_dim.setdefault(int(d), []).append(frame)
    smooth_ignored = int(frames.size) - len(kept) - sign_flips
    return _SpikeScan(
        deltas=deltas, dim=dim, thr=thr, discrete_dims=discrete_dims,
        spike_ratio=spike_ratio, window=window, kept=kept,
        sign_flips=sign_flips, smooth_ignored=smooth_ignored,
        envelope_runs=envelope_runs, paired_spike=paired_spike,
        spike_frames=sorted(set(spike_frames)),
        spike_frames_by_dim={k: sorted(set(v)) for k, v in spike_frames_by_dim.items()},
        hit_sources=hit_sources,
        global_hits=global_hits, local_hits=local_hits,
    )


def check_action_jump(
    arr: np.ndarray,
    res: EpisodeResult,
    thresholds: list[float],
    config: dict[str, Any],
    fps: float | None = None,
    dim_names: list[str] | None = None,
    diff_ref: list[float] | None = None,
) -> None:
    scan = _scan_spikes(arr, thresholds, config, prefix="action_jump", min_frames=2,
                        fps=fps, dim_names=dim_names, diff_ref=diff_ref)
    if scan is None or not scan.kept:
        return
    kept = scan.kept
    kept_deltas = np.array([scan.deltas[f, d] for f, d in kept], dtype=float)
    worst_pos = int(np.argmax(kept_deltas))
    # 超阈幅度分级：这个阈值是「每集峰值」的 3σ 上界，本身就在分布尾部，
    # 所以 1.0~1.5 倍的命中几乎都是「快速但连续」的正常动作，报成 warning 只会制造
    # 稳定误报（实测 pusht 17/206）。真正的跳变通常远超阈值，按倍数区分。
    worst_dim = kept[worst_pos][1]
    exceed_ratio = float(kept_deltas[worst_pos] / max(float(scan.thr[worst_dim]), 1e-9))
    downgrade_ratio = float(cfg_get(config, "action_jump.downgrade_ratio", 1.5))
    escalate_ratio = cfg_get(config, "action_jump.escalate_ratio")
    severity: str | None = None
    if escalate_ratio is not None and exceed_ratio >= float(escalate_ratio):
        severity = "error"
    elif exceed_ratio < downgrade_ratio:
        severity = "info"
    # 成对尖峰不做幅度降级：downgrade_ratio 针对「快速但连续」的正常运动，
    # 而成对 ±2π 脉冲是语义伪影（如 ±π 卷绕的忠实 delta），keep 会把它放回训练数据。
    # 下限 warning（进复核）；escalate_ratio 仍可升到 error。
    if scan.paired_spike > 0 and severity != "error":
        severity = "warning"
    if scan.global_hits and scan.local_hits:
        ref_source = "mixed"
    elif scan.global_hits:
        ref_source = "global"
    else:
        ref_source = "local"
    # 归一化污染证据（G5c）：成对脉冲会把该维的 std 抬高数个量级
    # （tokyo action dim5：4 个 ±2π 脉冲使 std 0.003 → 0.115），
    # 训练侧按 recorded stats 归一化会在这些帧上炸出离群值。
    # 只报证据不改 stats——修复与否由下游决定；reporter 聚合并对照 stats.json。
    stats_pollution: list[dict[str, Any]] = []
    if scan.paired_spike > 0:
        for d in sorted({d for _, d in kept}):
            pulse_frames = scan.spike_frames_by_dim.get(int(d), [])
            if not pulse_frames:
                continue
            col = arr[:, d]
            finite = col[np.isfinite(col)]
            if finite.size < 2:
                continue
            mask = np.ones(col.size, dtype=bool)
            for fr in pulse_frames:
                if 0 <= fr < mask.size:
                    mask[fr] = False
            trimmed = col[mask]
            trimmed = trimmed[np.isfinite(trimmed)]
            if trimmed.size < 2:
                continue
            stats_pollution.append({
                "dim": int(d),
                "spike_count": len(pulse_frames),
                "observed_std": round(float(np.std(finite)), 6),
                "trimmed_std": round(float(np.std(trimmed)), 6),
                "n_frames": int(col.size),
            })
    res.add(
        "action_jump",
        severity=severity,
        exceed_ratio=round(exceed_ratio, 2),
        jump_count=len(kept),
        max_delta=round(float(kept_deltas[worst_pos]), 4),
        thresholds_used=[round(float(t), 4) for t in scan.thr],
        discrete_dims=[int(x) for x in scan.discrete_dims],
        smooth_peaks_ignored=scan.smooth_ignored,
        sign_flips_ignored=scan.sign_flips,
        envelope_runs_ignored=scan.envelope_runs,
        spike_ratio=scan.spike_ratio,
        paired_spike=scan.paired_spike,
        spike_frames=scan.spike_frames[:20],
        ref_source=ref_source,
        **({"stats_pollution": stats_pollution} if stats_pollution else {}),
        worst_frame=kept[worst_pos][0],
        worst_dim=worst_dim,
        examples=[
            {"frame": f, "dim": d, "delta": round(float(scan.deltas[f, d]), 4),
             "threshold": round(float(scan.thr[d]), 4)}
            for f, d in kept[:5]
        ],
    )


def _is_pi_wrap(prev: float, nxt: float, delta: float, tol: float,
                slack: float = 0.0) -> bool:
    """±π 表示卷绕判据：两侧端点分别贴住 −π/+π（容差内），且 |Δ| ≈ 2π。

    刻意不用「整维历史值域 ⊆ [−π,π]」——合法摆动维（tokyo dim3 实测）的值域
    也在该区间内，会被误豁免；端点判据只认真正跨边界的那个 transition。

    ``slack`` 处理「采样点落在边界内侧」：真机 120Hz 卷绕前后两帧常停在
    −3.07 / +3.03，距 ±π 有 0.07~0.11，严格端点容差抓不到，于是同一次卷绕
    又被 state_jump 报一遍（kuavo4 全量审计：35 条 state_jump 里 26 条属此）。
    放宽判据仍要求两端都在 [−π,π] 内，只把 |Δ| 距 2π 的允许偏差扩到 slack。
    """
    two_pi = 2.0 * math.pi
    up = abs(prev - (-math.pi)) <= tol and abs(nxt - math.pi) <= tol
    down = abs(prev - math.pi) <= tol and abs(nxt - (-math.pi)) <= tol
    if (up or down) and abs(delta - two_pi) <= tol:
        return True
    if slack <= 0.0:
        return False
    inside = (-math.pi - tol <= prev <= math.pi + tol
              and -math.pi - tol <= nxt <= math.pi + tol)
    return inside and abs(delta - two_pi) <= slack


def check_state_jump(
    arr: np.ndarray,
    res: EpisodeResult,
    thresholds: list[float],
    config: dict[str, Any],
    fps: float | None = None,
    dim_names: list[str] | None = None,
    diff_ref: list[float] | None = None,
) -> None:
    """state 单帧突跳（追踪丢失、设备重置、瞬移）的软规则。

    与 action_jump 的判据一致（超阈值 + 相对邻域尖峰），但只报 warning：
    state 突跳可能来自真实快速运动，也可能只是采集中断，必须人工确认；
    RULE_MAP 中该规则 tier=soft，策略层永远不会据此自动剔除。

    命中里满足 ±π 卷绕判据（端点分别贴 ±π、|Δ|≈2π）的部分是表示层等价
    而非数据缺陷：转入独立的 info 级 `state_wrap` 留痕（数据自洽、不修复，
    下游按连续量使用需自行 unwrap），避免把合法表示当成突跳送复核。
    端点容差之外还有 `state_jump.wrap_slack`：真机采样点常停在边界内侧
    （−3.07 / +3.03），严格端点判据漏掉后同一次卷绕会被本规则重复报一次。
    """
    if not cfg_get(config, "state_jump.enabled", True):
        return
    scan = _scan_spikes(arr, thresholds, config, prefix="state_jump", min_frames=3,
                        fps=fps, dim_names=dim_names, diff_ref=diff_ref)
    if scan is None or not scan.kept:
        return
    wrap_tol = float(cfg_get(config, "state_jump.wrap_endpoint_tol", 0.05))
    wrap_slack = float(cfg_get(config, "state_jump.wrap_slack", 0.30))
    wraps: list[dict[str, Any]] = []
    real_hits: list = []
    for f, d in scan.kept:
        prev_v = float(arr[f, d])
        next_v = float(arr[f + 1, d])
        if _is_pi_wrap(prev_v, next_v, float(scan.deltas[f, d]), wrap_tol, wrap_slack):
            wraps.append({
                "frame": int(f + 1),
                "prev": round(prev_v, 4),
                "next": round(next_v, 4),
                "delta": round(float(scan.deltas[f, d]), 4),
                "dim": int(d),
            })
        else:
            real_hits.append((f, d))
    if wraps:
        res.add(
            "state_wrap",
            wrap_ignored=len(wraps),
            examples=wraps[:5],
        )
    if not real_hits:
        return
    kept = real_hits
    kept_deltas = np.array([scan.deltas[f, d] for f, d in kept], dtype=float)
    worst_pos = int(np.argmax(kept_deltas))
    # 按真实命中（剔除卷绕后）汇总 ref 来源，避免把只出现在 wrap 上的 global 算进来
    sources = {scan.hit_sources.get((f, d), "local") for f, d in kept}
    ref_source = "mixed" if len(sources) > 1 else next(iter(sources))
    res.add(
        "state_jump",
        severity="warning",  # 软规则上限：即使配置成 error 也只提示复核
        jump_count=len(kept),
        max_delta=round(float(kept_deltas[worst_pos]), 4),
        thresholds_used=[round(float(t), 4) for t in scan.thr],
        discrete_dims=[int(x) for x in scan.discrete_dims],
        paired_spike=scan.paired_spike,
        ref_source=ref_source,
        worst_frame=kept[worst_pos][0],
        worst_dim=kept[worst_pos][1],
        # 只记录真实突跳的物理帧（diff 索引 +1），不含已转去 state_wrap 的
        # ±π 卷绕帧——那不是缺陷，不能混进跳变证据
        spike_frames=sorted({int(f) + 1 for f, _ in kept}),
        note="state 单帧突跳，疑似追踪丢失/重置/瞬移，需人工确认",
        examples=[
            {"frame": f, "dim": d, "delta": round(float(scan.deltas[f, d]), 4),
             "threshold": round(float(scan.thr[d]), 4)}
            for f, d in kept[:5]
        ],
        **({"wrap_ignored": len(wraps)} if wraps else {}),
    )