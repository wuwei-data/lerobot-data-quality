# 第五轮：源级样本扩展（8 个新采集源，2026-12-21）

## 为什么做这一轮

第四轮结束时，可判报警 625 条、属实 617 条，但**这些报警只来自 8 个采集源**。
误报的诱因（角度卷绕、首帧瞬变、单位与坐标约定）在同一套采集脚本下高度相关，
所以"集数"不是有效样本量，"源数"才是。

这一轮从 HF 镜像再下 8 个源，把源级样本扩到 16 个，并按源分别统计，而不是把报警混在一起算。

## 数据（`data/hf_round5/`）

| 源 | 仓库 | 集数 | 帧数 | fps | 版本 | 类型 |
|---|---|---:|---:|---:|---|---|
| g1_plate | `vruga/g1-plate-lerobot` | 160 | 120,667 | 50 | v3.0 | 真机 G1 |
| g1_inspire_cube | `PID0930/g1-inspire-pick-cube-gr00t-lerobot` | 9 | 3,979 | 30 | v2.1 | 真机 G1 + Inspire |
| g1_apple_v3 | `tysyuvraj/g1-apple2plate-lerobot` | 186 | 28,994 | 30 | v3.0 | 真机 G1（第四轮 v2.1 的姊妹版） |
| xarm_lift | `lerobot/xarm_lift_medium` | 800 | 20,000 | 15 | v3.0 | xArm |
| xarm_push | `lerobot/xarm_push_medium` | 800 | 20,000 | 15 | v3.0 | xArm |
| aloha_insertion | `lerobot/aloha_sim_insertion_human` | 50 | 25,000 | 50 | v3.0 | 仿真 aloha |
| aloha_transfer | `lerobot/aloha_sim_transfer_cube_scripted` | 50 | 20,000 | 50 | v3.0 | 仿真 aloha |
| so101_pickplace | `lerobot/svla_so101_pickplace` | 50 | 11,939 | 30 | v3.0 | 真机 SO101 |

合计 **2,105 集 / 250,579 帧 / 8 个源**，下载约 1.5GB。

## 每源结果

| 源 | 处置 | 报警裁决 | 报警/千帧 |
|---|---|---|---:|
| g1_plate | 复核 10 | `frame_count_abnormal` 10 条（待人工） | 0.083 |
| g1_inspire_cube | **剔除 1** | `static_episode` 1 条（属实） | 0.503 |
| g1_apple_v3 | 复核 1 / 保留 5 | `action_jump` 5 条（属实）＋ 长度分布 1 条 | 0.207 |
| xarm_lift | 全部保留 | 无 | 0 |
| xarm_push | 全部保留 | 无 | 0 |
| aloha_insertion | 全部保留 | 无 | 0 |
| aloha_transfer | 全部保留 | 无 | 0 |
| so101_pickplace | 保留 50 | `action_jump` 1 条（属实） | 0.084 |

- **可判定 7 条（6 条跳变 + 1 条空转）全部属实，误报 0。**
- 另外 12 条 `frame_count_abnormal` 全部是"行数与 meta 一致、长度分布异常"，属提示级，不产生 drop。

## 三条结论

### 1. 8 个源里 5 个零报警

`xarm_lift` / `xarm_push` / `aloha_insertion` / `aloha_transfer` / `so101_pickplace`
共 1,750 集、96,939 帧，一条报警都没有。加上此前的源，"零报警源"占比过半。

### 2. 报警率按源分层后差异很大，不能用全局均值外推

各源报警率从 0 到 0.50/千帧，中位数 0；最高的 `g1_inspire_cube` 只有 9 集、3,979 帧，
一条报警就把它的每千帧率拉到 0.50。**这正说明小源上的比率极不稳定**，只能说
"在这些源上没有观测到误报"，不能说"每千帧误报率是 0.08"。

### 3. 长度分布规则偏敏感，但无害

12 条 `frame_count_abnormal` 全部是"行数正确、只是长度偏离同批分布"，
在 2,105 集里命中 0.57%。它不产生 drop，但会增加复核队列。
建议后续把该规则在集数少于 20 的源上降级为提示，或按分源分位数而不是全局分位数判定。

## 外部有效性（必须写清）

- 8 个源里 `xarm_lift` / `xarm_push` / `aloha_*` / `so101` 都出自 `lerobot` 官方仓库，
  `g1_apple_v3` 与第四轮的 `g1_apple2plate_v21` 是同一作者的版系统；
  真正的第三方独立采集方约 4 家。
- 因此本轮把源级样本从 8 扩到 16，但**独立采集方只从约 4 家增加到约 8 家**。
- 结论的作用域：公开 LeRobot 数据集上的 16 个源、约 8 家独立采集方。
  跨到具体客户的真机数据仍需重新标定阈值，这一点不能被"零误报"掩盖。

## 累计口径

| 轮次 | 可判定 | 属实 | 精确率 |
|---|---:|---:|---:|
| 一（修复后复算） | 600 | 592 | 98.7% |
| 二 | 1 | 1 | — |
| 三（点云负控） | 0 | — | 分母为 0 |
| 四 | 24 | 24 | 100% |
| 五（本轮） | 7 | 7 | 100% |
| **合计** | **632** | **624** | **98.7%** |

## 复跑

```bash
python main.py --dataset_path data/hf_round5/g1_plate \
    --output_dir outputs/audit_r5_g1_plate --skip-clean --skip-plots --no-cli --workers 8
python -m evaluation.alarm_precision --all \
    --report g1_plate=outputs/audit_r5_g1_plate/quality_report.json \
    --out reports/alarm_precision_round5_20261221.csv
```
