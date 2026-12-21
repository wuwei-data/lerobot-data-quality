# 第四轮审计：从 HF 新下的三台机器人（2026-12-21）

## 目的

前三轮的样本全部来自本地已有数据。这一轮从 Hugging Face（走 `hf-mirror.com`）重新下载
三类平台上没有测过的数据集——人形、机械臂、点云——用同一套规则跑一遍，看是否会出现新的误报形态。

## 数据（均通过镜像下载，`data/hf_round4/`）

| 类别 | 仓库 | 集数 | 帧数 | fps | 版本 | robot_type | 体积 |
|---|---|---:|---:|---:|---|---|---:|
| 人形 | `tysyuvraj/g1-apple2plate-lerobot-v21` | 186 | 28,994 | 30 | v2.1 | `Unitree_G1_Dex1_UpperBody_2Cam` | 0.76GB |
| 机械臂 | `lerobot/svla_so100_stacking` | 56 | 22,956 | 30 | v3.0 | `so100` | 0.55GB |
| 点云 | `rishabhrj11/gym-xarm-pointcloud-v0` | 53 | 21,167 | 50 | v3.0 | `gym-xarm` | 0.18GB |

选型标准：必须是 LeRobot 结构（`meta/info.json` + `data/` + `videos/`）、公开可下、单个体积 < 1GB。
人形排除了 `USC-PSI-Lab/humanoid-everyday`（935GB）；点云只找到 `rishabhrj11` 系列是 LeRobot 格式，
选了 `-v0`（53 集）而不是本地已有的 50 集版本，保证是没测过的数据。

## 质检结果

| 数据集 | 保留 | 修复 | 复核 | 剔除 | 剔除帧数 |
|---|---:|---:|---:|---:|---:|
| g1_apple2plate | 185 | 0 | 1 | 0 | 0 |
| svla_so100_stacking | 51 | 0 | 1 | **4** | 617 |
| xarm_pointcloud_v0 | 39 | 0 | 14 | 0 | 0 |

## 审计裁决（`reports/alarm_precision_round4_20261221.csv`）

| 规则 | 条数 | 裁决 |
|---|---:|---|
| `state_jump` | 14 | 全部 `TRUE_SPIKE` |
| `action_jump` | 6 | 全部 `TRUE_SPIKE` |
| `static_episode` | 4 | 全部 `TRUE` |
| `frame_count_abnormal` | 5 | `NEEDS_HUMAN`（分布判断，机器判不了） |

**可判定 24 条全部属实，误报 0。**

## 三条发现

### 1. 真剔除了 4 集：`svla_so100_stacking` 的空转采集

4 集被判 `static_episode` 并剔除（617 帧）。独立复算：这 4 集的 action 各维标准差最大值为
`0.000e+00`——机器人确实没动。这是本轮唯一产生 drop 的数据集，也说明规则在公开数据集上
能抓到真实的无效采集，而不只是在新机器人上保持沉默。

### 2. 点云数据集 14 条报警全部集中在「首帧 → 第二帧」

`xarm_pointcloud_v0` 的 14 条 `state_jump` 全部落在 episode 的第 0→1 行，Δ 在 0.63–0.97，
而该维阈值约 0.6。

**先排除了跨集边界算错**：以 ep4 为例，集内第 0→1 行 Δ=0.6315（与报告一致），
而上一集末行到本集首行的 Δ 只有 0.1841——差分没有跨越集边界。

所以这是**采集端首帧瞬变**：每集开始时姿态还没收敛，第一帧与第二帧差异过大。
系统性出现在 14/53 集，属流程问题，不是规则误报。建议采集端在复位后等待一帧稳定再开始记录，
或在校验里对「首帧瞬变」单独给一个低优先级标签。

### 3. 人形数据集很干净

`g1_apple2plate` 186 集只有 1 条 `action_jump`（ep117 第 148 行，Δ=1.5924），
复算为单帧尖峰。同一套阈值在 G1 上身 16 维上工作正常，没有出现形态适配问题。

## 累计口径

| 轮次 | 可判定 | 属实 | 误报 | 精确率 |
|---|---:|---:|---:|---:|
| 第一轮（修复后复算） | 600 | 592 | 8 | 98.7% |
| 第二轮（G1 + 双 LiDAR） | 1 | 1 | 0 | — |
| 第三轮（点云负控） | 0 | — | 0 | —（分母为 0） |
| 第四轮（本轮） | 24 | 24 | 0 | 100% |
| **合计** | **625** | **617** | **8** | **98.7%** |

## 局限

- 三个数据集都偏小（2–3 万帧），且都是公开数据集，不能替代目标公司的真机数据；
- `frame_count_abnormal` 的 5 条仍需人工看长度分布；
- 点云侧只有 `gym-xarm` 一家可测，别的形态（如激光雷达、深度转点云）仍未覆盖。

## 复跑

```bash
python -c "from huggingface_hub import snapshot_download as s; \
  [s(repo_id=r, repo_type='dataset', local_dir=f'data/hf_round4/{n}') for n, r in \
   {'g1_apple2plate': 'tysyuvraj/g1-apple2plate-lerobot-v21', \
    'svla_so100_stacking': 'lerobot/svla_so100_stacking', \
    'xarm_pointcloud_v0': 'rishabhrj11/gym-xarm-pointcloud-v0'}.items()]"
python main.py --dataset_path data/hf_round4/svla_so100_stacking \
    --output_dir outputs/audit_r4_so100 --skip-clean --skip-plots --no-cli --workers 8
python -m evaluation.alarm_precision --all \
    --report so100=outputs/audit_r4_so100/quality_report.json \
    --out reports/alarm_precision_round4_20261221.csv
```
