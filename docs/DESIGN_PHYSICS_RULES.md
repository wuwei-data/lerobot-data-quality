# 人形数据物理校验接入设计（v2）

> 状态：提案，待评审。2026-12-17。
> 取代《G1 MuJoCo 只读物理校验接入设计（草案）》。草案的治理框架（默认关闭、只读、只给 review、可整体丢弃）保留，阈值、决策门和工作量按本次实测重写。
> 配套文件：`DESIGN_PHYSICS_RULES.review_sheet.csv`（38 个 episode 的物理指标与人工抽核表）。

## 0. 结论

1. **先标注，后接入。** 在本地仅有的两个人形数据集（38 个 episode）上，穿透规则的独立命中是 0，滑移有 9 条独立命中但没有标签能说明它们是不是坏数据。先花半天人工标注 11 条，再决定要不要写规则。
2. **只接一条规则。** `phys_penetration`（脚底穿透）进规则表；滑移和腾空只落指标表，不进规则表。草案里的关节限位规则与现有 `joint_limit_violation` 重复，删除。
3. **不写新的正运动学。** `tools/mujoco_check_urdf.py` 已有容器入口和全部指标，把核心函数抽成模块即可。
4. **有一个前置缺陷必须先修。** 软规则和普通警告同时出现时，`--on-review drop` 会把整集剔除，"软规则永不自动剔除"的承诺在这个组合下不成立，现有的 `state_jump` 就受影响。

最小决策成本是 M0 + M1（约 0.75 人日开发 + 0.5 人日评审）。标注确认率不到 50% 就到此为止，不进入 M2。

## 1. 相对草案和上一轮评审的修正

| 项 | 草案 / 上一轮说法 | 本次核实 | 处理 |
|---|---|---|---|
| 容器入口 | 上一轮说需要新写 parquet 到工具的入口 | 工具里已有 `load_lerobot_container` 和 `check_lerobot`（`--lerobot`），只是没在容器上跑过、EVAL 里没留痕 | 不新写入口，直接复用 |
| 四元数顺序 | 未知，`wxyz` 还是 `xyzw` 只能靠数值验证 | 已验证是 `wxyz`：接触占比 75–80%；按 `xyzw` 解释只有 0–3% | 写进 profile，并加运行期自检 |
| 滑移条件 | 上一轮建议把"持续帧数"写进配置 | "连续 ≥3 帧或占接触帧 ≥1%"在容器上命中 35/38，没有分辨力 | 不采用。按 episode 的 p95 判，且先只落指标表 |
| 独立命中率门 | 草案要求 ≥ 10% | 穿透实测 0/38 | 取消下限，改为如实报告 |
| 足端口径 | 用踝原点 | 踝原点减 `sole_offset=0.035`；地面参考按 episode 估计 | 沿用 §17 口径 |
| 关节限位 | 新增 `mj_joint_limit` | 已有 `joint_limit_violation`；§17 在 521 条 CSV 上 0 越限 | 删除 |

## 2. 实测依据

范围：`data/chingmu_classical_dance`（18 个 episode）和 `data/chingmu_subset`（20 个 episode），共 136,780 帧，120 fps，`observation.state` 36 维，维度名为空。其余本地数据集是机械臂，不适用。

| 项 | 结果 |
|---|---|
| 耗时 | 46 µs/帧，13.7 万帧单进程 6.3 s |
| 两套正运动学一致性 | MuJoCo 版与 `verticals/gait_unit/kinematics.py` 的踝点位置差 0.000 mm |
| 穿透 > 10 mm 且 ≥ 3 帧 | 1/38（dance ep11：25.7 mm，5 帧） |
| 穿透最大值 > 6 mm / > 10 mm | 5/38 / 1/38 |
| 滑移 episode p95 > 0.3 m/s | 10/38（dance 7，subset 3） |
| 滑移 连续 ≥ 3 帧 > 0.3 m/s | 35/38 |
| 滑移 超速帧占接触帧 ≥ 1% | 33/38 |
| 腾空占比 > 30% | 8/38 |
| 地面参考中位 | −16.5 mm / −17.8 mm，与 §17 判读五一致 |
| 现有规则命中 | dance 1/18；subset 6/20，其中 2 条因帧数过长被剔除 |
| 物理独立命中 | 穿透 0 条（唯一命中 ep11 已被 `state_jump` 报出）；滑移 9 条 |
| 接触占比 | dance ep11 只有 4.2%，腾空多的片段本来就低；仅记录，不作为拦截条件 |

三点读法：

- 穿透阈值干净，但在这批数据上不带来新发现。它的价值在拦截系统性错误，比如重定向把根高度整体写偏，那种情况会大面积穿透。
- 滑移命中的 9 条独立样本集中在快节奏片段。踝点水平速度分不清"脚在地面滑"和"以前脚掌为轴转身"，所以这些命中可能大部分是真实动作。没有标签之前不能当规则用。
- 接触占比不能用来判朝向错配：唯一穿透命中 dance ep11 的接触占比只有 4.2%，腾空多的片段天然低接触。朝向错配的真信号是地面参考绝对值——正确顺序下中位 −16.5/−17.8 mm，误配 `xyzw` 时实测 1521.9 mm。

## 3. 目标与非目标

目标：

- 给适用的人形数据集提供可复核的物理指标，并让其中可信的一项（穿透）进入现有的复核流程。
- 默认关闭。关闭或不适用的数据集，`quality_report.json` 逐字节不变。
- 物理原因在任何配置下都不导致自动剔除。

非目标：

- 不做碰撞体和接触力求解。穿透是几何量，不是 MuJoCo 的接触结果。
- 不做修复。物理问题没有自动修复手段。
- 不处理根位姿缺失的数据集（本地 31 个数据集中的 29 个）。
- 不标定 `sole_offset`。§17 判读五指出它偏大约 17 mm；按 episode 估计地面后，这个偏差不影响穿透判定。

## 4. 方案

### 4.1 接入位置：规则，不是独立阶段

点云是独立阶段，因为它要另外流式读取重型特征，还有帧级清洗。物理校验只需要 `observation.state`，而它已经在逐集规则的入参里。所以做成一条规则，接在 `_validate_non_video` 里 `check_joint_limits` 之后。

串行、并行、流式三条路径都调用 `_validate_non_video`，这是唯一的接入点，不需要像点云那样另写报告、复核队列和回灌逻辑。

### 4.2 适用判定与自检

运行条件全部满足才启用，否则写 `skipped_checks["phys_penetration"]` 并说明原因：

| 条件 | 不满足时的原因文案 |
|---|---|
| `physics.enabled` 为 true | 未启用 |
| 配置了 `physics.profile` | 未配置 profile |
| `robot_type` 在 `physics.robot_types` 里（为空则不限） | robot_type 不在范围 |
| `observation.state` 维度等于 `physics.state_dim` | state 维度不符 |
| `physics.urdf` 与 `physics.limits` 两个文件存在 | profile 资源不存在 |
| 根朝向顺序是 `wxyz` 或 `xyzw` | 不支持的顺序 |
| 已安装 `mujoco` | 未安装 mujoco |

启用后逐集做自检（与指标计算共用同一次回放，不额外增加计算）：

1. **四元数模长**：全部帧模长在 1 ± `quat_norm_tol`（默认 0.02）内。
2. **地面参考范围**：本集脚底高度 1% 分位的绝对值 ≤ `max_abs_ground_mm`（默认 150 mm）。

自检不过时整体跳过该集的物理检查，并写一条 warning 级 `DatasetIssue`。第 2 项专门防布局或朝向顺序配错：本次实测正确顺序下地面参考中位 −16.5/−17.8 mm，误配 `xyzw` 时是 1521.9 mm，150 mm 这条线两侧都有余量。容器的维度名是空的，布局只是约定，自检把约定变成运行期检查。

**接触占比不作为拦截条件**，只写进指标表。原设计打算用「中位数 ≥ 20%」判朝向错配，实施时删掉了：唯一穿透命中 dance ep11 的接触占比只有 4.2%，腾空多的片段天然低接触，拿它拦截会误杀真命中。

**地面参考 ≤150 mm 是一条绝对阈值，隐含 profile 的硬前提：数据集采集时地面接近 z=0。** 本地两个 chingmu 容器满足（根高度以地面为基准），150 mm 相对实测中位约 17 mm 有余量。代价是：若后续接入的数据集整体根高度有常量偏移（地面不在 0），该自检会误拦并整体跳过物理检查——是"漏检"而非"误报"，不会污染复核队列。

解除这个前提需要改成相对判据（例如脚底 1% 分位与根高度中位数之差），但它会随动作形变，本次未标定到可用精度，列为未决问题（§6），不在这次实施范围内。

### 4.3 规则与指标

| 名称 | 口径 | 阈值 | 去向 |
|---|---|---|---|
| `phys_penetration` | 脚底高度 = 踝点 z − `sole_offset`，取双脚较低者；地面参考 = 该 episode 脚底高度的 1% 分位；深度 = 地面参考 − 脚底高度 | 深度 > 10 mm 的帧 ≥ 3 | 规则，warning，`tier=soft` |
| 穿透预警 | 同上 | 深度 > 6 mm 的帧数 | 仅指标表 |
| 滑移 | 仅在连续三帧都接触的帧上计算踝点水平速度 | p95、超速帧占比、最长连续段、最大值及帧号，超速线 0.3 m/s | 仅指标表 |
| 腾空 | 双脚都不接触的帧占比 | 无 | 仅指标表 |

`phys_penetration` 的证据字段：`max_depth_mm`、`deep_frames`、`deep_frame_range`、`ground_ref_mm`。

指标表写成中间产物 `phys_metrics.csv`（每集一行），不写进 `EpisodeResult.reasons`。原因是一旦进 `reasons`，哪怕严重度是 info，这一集在 `valid_episodes` 和健康度里也会被算成异常。

### 4.4 处置与治理

- **上限是 review。** `tier=soft`，即使配置成 error 也不自动剔除。
- **前置修复（M0）。** `pipeline/policy.py` 的 `_decide_one` 第 7 步：存在软规则时一律返回 review，不看 `on_review`。现在 `["state_jump", "action_jump"]` 在 `--on-review drop` 下会得到 drop，已复现。
- **命中熔断。** 适用 episode 中命中比例超过 `max_hit_ratio`（默认 0.5）时，清掉全部 `phys_penetration` 原因，改记一条 warning 级 `DatasetIssue`。阈值配错时这条先拦住，不往复核队列里灌几百行。本次的滑移"持续帧数"条件命中 92%，就是它要拦的形态。
- **复核队列。** `_summarize_details` 的摘要键加入上面四个证据字段。
- **增量模式。** 物理阈值写入 `resolved_thresholds["physics"]`，改阈值后现有机制会判定需要重检（M2 用测试确认）。

### 4.5 配置

```yaml
defaults:
  physics:
    enabled: false
    profile: null               # 例："g1_29dof_mocap"，必须显式配置才生效
    robot_types: []             # 例：["chingmu_mocap_g1"]；空列表 = 不限机型
    state_dim: 36
    root_quat_order: wxyz       # 本地 chingmu 容器实测为 wxyz
    urdf: tests/assets/g1_description/g1_29dof.urdf
    limits: config/g1_29dof_limits.json   # 29 个关节的列序取 limits 的键序
    sole_offset: 0.035
    contact_thresh: 0.02
    penetration:
      max_depth: 0.010          # m
      warn_depth: 0.006         # 仅指标表
      min_frames: 3
    slip:
      speed: 0.3                # m/s，仅指标表
    selfcheck:
      quat_norm_tol: 0.02
      max_abs_ground_mm: 150    # 地面 z≈0 的硬前提；朝向错时地面参考会到 1.5 m
      min_contact_ratio: 0.0    # 仅记录到指标表，0.0 = 不拦截；保留此键兼容旧配置
    max_hit_ratio: 0.50

severity:
  phys_penetration: warning
```

实现采用**单层 `defaults.physics`**（不是原设计设想的 `profiles:` 嵌套），因为当前只有一份 G1 profile；`profile` 是一个名字标签，参数就在同一层。上面示例与 `config/default.yaml` 的实际内容逐键一致——照抄即可用。

`DEFAULT_CONFIG`（`pipeline/config.py`）与 `config/default.yaml` 两处都加了 `physics` 节，否则 `validate_config` 会把用户配置里的这个键报成未知项。selfcheck 三个键的默认值在两处一致：`quat_norm_tol=0.02`、`max_abs_ground_mm=150.0`、`min_contact_ratio=0.0`。`selfcheck.episodes` 在实施后不再使用（自检改为逐集），已从示例删掉——若旧配置里有这个键，`validate_config` 不认识它，需要去掉。

### 4.6 改动清单

| 文件 | 改动 |
|---|---|
| `pipeline/policy.py` | 第 7 步软规则修复；`_summarize_details` 加证据键 |
| `verticals/gait_unit/physics.py`（新） | 从工具脚本迁入 `parse_urdf`、`build_mjcf`、`compile_model`、`replay`；新增数组进、标量出的 `episode_metrics` |
| `tools/mujoco_check_urdf.py` | 保留命令行，改为从上面的模块导入并再导出。§17 的复现命令和 `tests/test_mujoco_check_urdf.py` 的导入路径都不变 |
| `pipeline/validator/physics.py`（新） | profile 加载、自检、`check_physics`、进程内模型缓存 |
| `pipeline/validator/__init__.py` | `_validate_non_video` 加一次调用；循环前跑自检；循环后做熔断 |
| `pipeline/validator/types.py` | 规则表加 `phys_penetration` |
| `pipeline/config.py`、`config/default.yaml` | `defaults.physics`、`severity.phys_penetration` |
| `main.py` | 写 `phys_metrics.csv` 中间产物，流程不变 |
| `docs/ARCHITECTURE.md`、`docs/EVAL.md` | 规则表、§18 评估记录 |
| `docs/CODE_MAP.md`（本地文件，仓库策略上不公开） | 模块表；只改本地，不进 commit |

运行期只用 MuJoCo 做正运动学：§17 的阈值是用它测的，它比 numpy 版快约 10 倍。numpy 版不进运行期，只作为测试里的独立对照。

### 4.7 测试

- 关闭或各种不适用条件下，`quality_report.json` 与接入前逐字节一致，`skipped_checks` 带对应原因。
- 同一数据集在串行、并行、流式三种模式下结论一致。
- 自检：用 `xyzw` 顺序构造数据，确认被拦下且不产生规则命中。
- 两套正运动学对账：踝点位置差小于 1e-6 m。
- 性质测试：物理原因与任何其他规则组合，在 `severity=error` 和 `--on-review drop` 下都不出现 drop。
- 熔断：构造 100% 命中，确认原因被清空且有 `DatasetIssue`。
- 增量：改 `penetration.max_depth` 后相关 episode 被重检。

## 5. 里程碑

| 阶段 | 内容 | 工作量 | 退出条件 |
|---|---|---|---|
| M0 前置修复 | 修 `_decide_one` 第 7 步，补性质测试 | 0.25 人日 | 4.7 的性质测试通过 |
| M1 取数与标注 | 抽核表已生成；给 `verticals/gait_unit/viewer.py` 加 `--lerobot-root` 和 `--episode`，导出 .rrd 并画接触与滑移色带；人工标注 11 条 | 0.25 人日开发，0.5 人日评审 | 11 条都有 `reviewer_verdict` |
| M2 接入 | 4.2 到 4.7 | 1 人日 | 4.7 全部通过 |
| M3 评估 | 两个容器和 521 条 CSV 走规则重跑，记录到 EVAL §18 | 0.5 人日 | 串行耗时增量不超过现有质检的 30% |

M1 之后的分叉：

| 标注结果 | 后续 |
|---|---|
| 滑移确认率 ≥ 50% | 把 `phys_foot_slip` 注册为 warning、`soft` 规则，判据用 episode p95 > 0.3 |
| 穿透确认率 ≥ 50% | `phys_penetration` 保持 warning |
| 两项都低于 50% | 只保留指标表，不进规则表，方案归档 |

### 5.1 标注协议（`docs/DESIGN_PHYSICS_RULES.review_sheet.csv`）

标注者只需填 `reviewer_verdict` 和 `reviewer_note` 两列，判定准则三行：

| 取值 | 判定准则 |
|---|---|
| `真滑移` | 回放中脚底持续贴地且可见水平位移，不是绕竖轴转身；`slip_max_frame` 附近能看出脚掌在地面上拖动 |
| `转身误报` | 该帧段是原地转身/摆腿，脚抬起或以脚掌为轴旋转；踝点水平速度来自转动半径，不是滑移 |
| `不确定` | 无视频、帧段太短或两种特征都像；不要猜，计入"未确认"，不推动规则升级 |

确认率 = `真滑移` /（`真滑移` + `转身误报`），`不确定` 不计入分母但单独报告。只有确认率 ≥ 50% 且 `真滑移` ≥ 5 条才把 `phys_foot_slip` 注册为规则。当前 CSV 里 `reviewer_verdict` 全空——**滑移未注册规则是因为标注未完成，不是"判定滑移无害"的结论**。

标注需要可视化。这两个容器没有视频，`rerun` 目前也没装（`pip install lerobot-data-quality[viz]`）；导出入口见 §5.2。

### 5.2 回放导出与验证状态

```bash
python -m verticals.gait_unit.viewer --lerobot-root data/chingmu_subset \
    --episode 9 --save ep9.rrd
```

色带数据构造（`phys/contact`、`phys/slip` 布尔轨）已抽成不依赖 `rerun` 的纯函数并有单测覆盖；`rrd` 写入参数组装也走该纯函数，但端到端写文件这一步本机未验证（`rerun-sdk` 安装因网络无响应终止）。有网络的环境安装后按上面命令跑一次，能打开 `.rrd` 且看到两条色带即闭合该外部门。

## 6. 风险与未决问题

- **穿透样本只有 1 条**，不足以判断确认率，而且它同时被 `state_jump` 报出。这一项的标注结论只能当参考。
- **地面参考自检依赖地面 z≈0。** `max_abs_ground_mm=150` 是绝对阈值，不是相对判据。根高度整体偏移的数据集会整体跳过物理检查（漏检、不误报）。正确解法是改用「脚底 1% 分位与根高度中位数之差」，但该差值随动作形变，本次未标定到可用精度。接入新数据集前先确认根高度基准，否则物理规则会静默不生效。
- **滑移口径的固有局限。** 踝点水平速度对转身动作会误报。如果标注确认误报为主，后续可以改用脚底前后两点，或扣掉绕竖轴转动引起的速度。这是 M2 之后的事。
- **`sole_offset` 偏大约 17 mm。** 按 episode 估计地面后不影响穿透判定，但会影响接触判定，进而影响滑移和腾空。换 G1 完整网格后应重新标定。
- **适用面窄。** 本地只有 2 个数据集适用，规则的价值取决于后续是否继续接入带根位姿的人形数据。
- **顺带发现。** 容器里 3 处膝关节"越限"幅度是 8.1e-08 rad，是限位值 2.8798 存成 float32 后的舍入。主链路的 `check_joint_limits` 默认容差 1e-6，不受影响；工具脚本的 `check_channels` 没有容差，会显示"2/20 越限"，建议加 1e-5 的容差。

## 附录：复现

```bash
# 容器级回放（约 10 s）
python tools/mujoco_check_urdf.py --lerobot data/chingmu_subset --json subset.json
python tools/mujoco_check_urdf.py --lerobot data/chingmu_classical_dance --json dance.json

# §17 的 CSV 全量回放（约 6 分钟，8 进程）
python tools/mujoco_check_urdf.py --sweep data/chingmu_motiondecode/samples --workers 8 --json sweep.json
```

## 附录 B：实施差异（2026-12-17）

方案已实施，以下是与原设计的偏差，原因均已验证：

1. **自检改为逐集执行**，不再按 5 个 episode 在主进程预抽。因为逐集本来就要跑一遍回放，直接用同一次回放的指标做判定，不增加计算；并行/流式路径也自然一致。
2. **接触占比不作为拦截条件**（默认 0.0）。唯一穿透命中 dance ep11 的接触占比只有 4.2%，按原设计 0.20 会被误拦。朝向配错改由地面参考绝对值 ≤150 mm 拦截：误配 `xyzw` 时实测地面参考 1521.9 mm。
3. **指标暂存在 `EpisodeResult.details["phys_metrics"]`**，随报告和增量缓存一起序列化；`phys_metrics.csv` 仍照常产出。这样增量复用的 episode 也有指标。
4. **滑移和腾空不注册规则码**，只进指标表，避免 `valid_episodes` 被 info 级原因算成异常。
5. `check_channels` 加 1e-5 rad 容差，修掉容器 float32 舍入造成的假越限。
6. 命中熔断在 validator 层实现：适用集 ≥5 且命中比例 >0.5 时撤销全部物理原因，并写 `phys_rule_flood` 数据集问题。

实测结果见 `docs/EVAL.md §18`。人工标注门仍待外部完成：抽核表 11 条待标注，标注者需用 `viewer --lerobot-root --episode --save` 导出回放；本机 rerun-sdk 安装未完成，导出未做端到端验证。

抽核表的口径与上表一致，由 `replay()` 的逐帧结果汇总得到；脚本是一次性的，没有入库。
