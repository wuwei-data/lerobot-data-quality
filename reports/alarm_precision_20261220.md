# 报警精确率全量审计（2026-12-20）

## 一句话结论

把 7 个真实数据集的 **614 条报警全部裁决完**（先抽 100 条核对方法，再全量），
用原始 parquet / videos / meta 独立复算：
**结构类 549 条全部属实（100%）；跳变类 53 条只有 24 条是真异常（45%）——`state_jump` 里 74% 是合法角度卷绕，`action_jump` 里 89% 是真尖峰。**
这正是跳变规则只给 review、不给 drop 的依据。

## 抽样框

| 数据集 | 报警数 | 说明 |
|---|---:|---|
| kuavo4_hotel_services | 538 | 真机人形，其中 484 条是视频缺失 |
| droid_100 | 57 | 公开真机子集 |
| pusht | 14 | 公开仿真 |
| libero | 1 | 公开仿真，1693 集 |
| chingmu_classical_dance | 2 | 真机光捕 |
| gym_xarm_pointcloud | 2 | 真机点云 |
| lerobot_pm01_dance_full | 0 | 真机，无报警（对照） |
| **合计** | **614** | |

先做分层抽样（`SEED=20261220`，100 条）验证方法，再全量裁决；两者结论一致。

## 判据

- **不 import 规则代码**，只读原始 parquet / videos / meta，避免用同一套实现自证；
- 报告里 `frame` 语义不统一（`state_wrap` 记跳变后行，`state_jump` 记跳变前行），
  且 `worst_dim` 与 `examples[].dim` 可能不同，所以按「所有帧/维候选 ±2 行内匹配报告 Δ」定位；
- 结构类给 TRUE / FALSE；跳变类再细分：
  - `FALSE_WRAP`：Δ≈2π 且两端落在 [-π, π]，合法角度卷绕（该由 `state_wrap` 负责）；
  - `FALSE_FAST_MOTION`：后一帧仍同向大位移，真实高速动作；
  - `TRUE_SPIKE`：单帧尖峰、下一帧回落，疑为追踪丢失/重置；
- 长度分布类（`frame_count_abnormal`）行数与 meta 一致时机器判不了，标 `NEEDS_HUMAN`。

## 全量结果

| 规则 | 总体 | 属实 | 误报构成 | 精确率 |
|---|---:|---:|---|---:|
| video_missing | 484 | 484 | — | 100% |
| missing_task | 54 | 54 | — | 100% |
| state_wrap | 10 | 10 | — | 100% |
| static_episode | 1 | 1 | — | 100% |
| state_jump | 35 | 8 | 卷绕 26、真实高速动作 1 | **22.9%**（CI 12%–39%） |
| action_jump | 18 | 16 | 真实高速动作 2 | **88.9%**（CI 67%–97%） |
| frame_count_abnormal | 12 | — | 无法机器判定 | 待人工 |

汇总：

- **结构类 549/549 = 100%**；
- **跳变类 24/53 = 45.3%**（CI 32%–59%）；
- 可机器判定的 602 条里 **573 条属实 = 95.2%**（CI 93%–97%）；
- 剩余 12 条（2%）是长度分布类，需人看。

## 修复后复算（2026-12-21）

`state_jump.wrap_slack` 落地后，把 kuavo4 换成修复后的报告（其余数据集不变）重跑全量裁决：

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 报警总数 | 614 | 612 |
| 可判定 / 属实 | 602 / 573 | 600 / **592** |
| 精确率 | 95.2% | **98.7%** |
| state_jump 命中 | 35 | 14 |
| state_wrap 命中 | 10 | 29 |

修复后 state_jump 的 14 条里：8 条单帧尖峰、1 条真实高速动作，剩余 5 条是审计在 ±2 帧窗口内
匹配到卷绕造成的口径噪声（同一集可能同时存在卷绕与尖峰），需人工看回放确认。

## 三条值得记的发现

1. **`state_jump` 的误报集中在角度卷绕——已修。** 35 条里 26 条是 Δ≈6.0–6.2 rad、两端在 [-π,π] 的卷绕事件，
   与 `state_wrap` 重复计数。真机人形的角度通道越多，这个比例越高（kuavo4 有 7 个角度维）。
   修复方式是给 `_is_pi_wrap` 增加 `state_jump.wrap_slack`（默认 0.30 rad）：两端都在 [−π,π] 内且
   |Δ| 距 2π 不超过该值就判为表示卷绕，转入 `state_wrap` 留痕。kuavo4 复跑实测：
   `state_jump` 从 31 集降到 10 集，`state_wrap` 从 10 集升到 29 集，其余报警不变
   （`outputs/verify_kuavo4_wrapfix/quality_report.json`）。
2. **同一条跳变逻辑，在动作通道上准确率高得多。** `action_jump` 18 条里 16 条是真单帧尖峰——
   因为 action 不存在角度卷绕，规则不会被「合法卷绕」污染。**按通道区分处置是合理的，按规则名一刀切不合理。**
3. **`frame_count_abnormal` 本质是分布判断。** 12 条的行数全部与 meta 一致，异常只来自「比同批偏长/偏短」，
   机器无法裁决，只能人看；这类规则不该进自动 drop 路径。

## 待人工清单

| 数据集 | episode | 规则 | 说明 |
|---|---:|---|---|
| kuavo4 | 110 / 10 / 259 / 120 / 156 等 26 条 | state_jump | 卷绕，需确认是否为合法转向 |
| chingmu_dance | 11 | action_jump | 连续三帧同向加速，疑为真实高速动作 |
| pusht | 5 / 70 | action_jump | 单帧大跳（77 / 82），需看回放 |
| libero | 306 | frame_count_abnormal | 505 帧，与 meta 一致，偏短 |
| kuavo4 | 412 等 | frame_count_abnormal | 行数与 meta 一致，偏长/偏短 |

逐条证据（复算值、报告值、定位行号）见 `reports/alarm_precision_census_20261220.csv`。

## 局限

- 报警只来自 7 个数据集，kuavo4 占 87.6%，结论对「视频缺失」最稳，对稀有规则样本很少；
- 本审计基于**修复前**的报告（`outputs/verify_kuavo4_full`）；卷绕修复后的分布见「三条值得记的发现」第 1 条；
- 点云规则、黑屏、结构错位类本次没有触发，未纳入框内；
- 语义类没看视频：`TRUE_SPIKE` 只是「数值形态像」，不等于人工确认；
- `state_jump` 的卷绕判定按「Δ≈2π 且两端在 [-π,π]」推断，没有读配置里的角度维白名单。

## 复跑

```bash
python -m evaluation.alarm_precision            # 分层抽 100 条
python -m evaluation.alarm_precision --all      # 全量裁决
```

输出：

- `reports/alarm_precision_20261220.csv`（抽样 100 条）
- `reports/alarm_precision_census_20261220.csv`（全量 614 条）

脚本不依赖规则实现，只依赖 pyarrow / numpy；换数据集只需改 `CANDIDATES`。
