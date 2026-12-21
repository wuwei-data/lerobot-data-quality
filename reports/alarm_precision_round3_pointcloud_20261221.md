# 第三轮审计：点云规则负控（2026-12-21）

## 目的

前两轮审计的都是帧表规则（跳变、时间戳、视频、任务、帧数）。**点云 8 条规则的误报率一直没量过**，
这一轮补上——前两轮的报告里也把这条写成了已知缺口。

## 数据

`data/gym_xarm_pointcloud`：真机 xArm，50 集 / 18,374 帧，30fps，
`observation.environment_state` 是 512×6 的点云（xyz + rgb），另有 3 路相机。

选它的原因：它是本地唯一一份真实记录的逐帧点云；`gym_xarm_pc_corrupt` 是注入缺陷集，
不能用来测误报（会人为制造 TP）。

## 方法

不跳点云步骤、不覆盖任何阈值：

```bash
python main.py --dataset_path data/gym_xarm_pointcloud \
    --output_dir outputs/audit_xarm_pc --skip-clean --skip-plots --no-cli --workers 8
```

核查点云报告的三处，确认规则真的执行了、而不是被静默跳过：

- `skipped_checks` 为空 —— 8 条规则都跑了；
- `reason_frequency` 里 8 条规则全部出现且计数为 0；
- `summary.total_frames = 18374`，`valid_frames = 18374`。

## 结果

| 项 | 值 |
|---|---|
| 处理帧数 | 18,374 |
| 点云报警 | **0**（8 条规则全部 0 命中） |
| 处置 | 18,374 帧全部 keep |
| 耗时 | 32.5s |

同一次运行里帧表质检报了 2 条 `state_jump`（ep6 / ep8），这两条在第一轮审计里已裁决为
`TRUE_SPIKE`（单帧尖峰、下一帧回落），不是误报。

## 怎么解读这个 0

- **不能算精确率**：分母为 0，`0/0` 没有意义。
- 能说：**观测到的点云误报为 0**，且按 rule of three，单帧误报率的 95% 上界是
  `3 / 18,374 ≈ 0.016%`。
- 不能说：点云规则“有效”。干净数据全绿只证明不误报，证明检出能力要靠注入集
  （`gym_xarm_pc_corrupt` 已在本仓库的历史验收里用过，本轮不重复）。

## 与前两轮的关系

| 轮次 | 覆盖 | 结论 |
|---|---|---|
| 第一轮 | 7 数据集 / 614 条报警 / 帧表规则 | 结构类 100%，跳变类 45%（修复后回升到 98.7%） |
| 第二轮 | 2 台新机器人 / 97 集 / 1 条报警 | 负控通过，误报 0 |
| 第三轮 | 点云 8 规则 / 18,374 帧 | 负控通过，误报 0，单帧 FP 上界 0.016% |

三轮合起来的口径是：**该量到的误报都量了，量不到的（召回、点云 TP）明确说清为什么量不到。**

## 复跑

```bash
python main.py --dataset_path data/gym_xarm_pointcloud \
    --output_dir outputs/audit_xarm_pc --skip-clean --skip-plots --no-cli --workers 8
# 看点云报告
python -c "import json;d=json.load(open('outputs/audit_xarm_pc/pointcloud_report.json',encoding='utf-8'));print(d['summary']);print(d['reason_frequency'])"
```
