# 第二轮报警审计：换机器人 / 换模态（2026-12-21）

## 目的

第一轮审计（614 条报警）集中在 kuavo4、droid、pusht、libero 等 7 个数据集上。
这一轮换两台**之前没审计过**的机器人，验证同一套规则会不会在新形态上产生误报——即负控。

## 数据

| 数据集 | 集数 | 帧数 | fps | codebase | 相机 / 模态 |
|---|---:|---:|---:|---|---|
| `g1_place_grape_error` | 43 | 41,278 | 30 | v2.1 | 3 路相机（129 个视频文件） |
| `dual_lidar_umi_filtered` | 54 | 52,067 | 30 | v3.0 | 2 路相机 + 双 LiDAR |

两台机器人的形态、数据版本、采集方式都不同；其中 `g1_place_grape_error` 本身就是一次失败采集
（名字里带 error），按经验最容易触发跳变与结构规则。

## 方法

与第一轮完全一致，不改任何阈值：

```bash
python main.py --dataset_path data/real_humanoid/g1_place_grape_error \
    --output_dir outputs/audit_g1_grape --skip-clean --skip-plots --no-cli --workers 8
python main.py --dataset_path data/dual_lidar_umi_filtered \
    --output_dir outputs/audit_dual_lidar --skip-clean --skip-plots --no-cli --workers 8
python -m evaluation.alarm_precision --all \
    --report g1_grape=outputs/audit_g1_grape/quality_report.json \
    --report dual_lidar=outputs/audit_dual_lidar/quality_report.json \
    --out reports/alarm_precision_round2_20261221.csv
```

## 结果

| 数据集 | 质检耗时 | 报警 | 处置 | 审计裁决 |
|---|---:|---:|---|---|
| g1_place_grape_error | 19.1s | 1 条 `action_jump`（info） | 全部 keep | **TRUE_SPIKE** |
| dual_lidar_umi_filtered | 30.4s | 0 | 全部 keep | — |

唯一一条报警：`ep3` 第 664 行，`action` 单帧位移 Δ=1.1781，下一帧回落，属单帧尖峰
（疑为追踪丢失/重置），与第一轮 puSHt 上的形态同类。**误报 0 条。**

合计 **97 集 / 93,345 帧 / 2.4 万个 episode-rule 机会**（97 集过 24 条规则），只出现 1 条 info 级报警。

## 解读

- **负控通过**：换成另一台人形（G1）和一套带 LiDAR 的 UMI 数据后，规则没有产生新的误报。
  这支持第一轮的结论——误报主要来自「角度卷绕被重复报」这一个具体缺陷，而不是规则对新形态过敏。
- **不能说召回**：零报警既可能是数据干净，也可能是规则没覆盖到该形态的问题。
  召回要靠注入基准（第一轮那 385 次注入）而不是干净数据。这一轮不提供召回证据。
- **两台机器人 fps 不同（30）但维度布局不同**，自适应阈值按维计算，没有出现「换个机器人阈值全崩」的情况。

## 待人工

- `g1_place_grape_error` ep3 第 664 行：看回放确认是追踪丢失还是真实的快速抓取动作。

## 局限

- 两个数据集都偏小（41k / 52k 帧），且 `dual_lidar_umi_filtered` 0 报警，信息量有限；
- LiDAR 点云规则路径本轮**没有触发**（该数据集点云特征未进入质检清单），点云规则的误报率仍未量过；
- 未覆盖高帧率（120fps）新机器人；第一轮的 chingmu 已覆盖 120fps 光捕。
