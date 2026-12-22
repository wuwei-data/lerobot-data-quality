# 数据飞轮：回流、复核、版本与部署

本文回答三个问题：这批数据从哪来、被怎么处置、又喂给了哪一版策略。附 5 分钟演示步骤与 Linux 部署方式。

范围说明：本仓库做的是**数据质量治理与回流编排**，不含遥操作采集、真机控制或模型训练。文中出现的 `round / policy_version / collection_mode` 是批级元数据，用来把数据与轮次、策略版本关联起来；没有真机实验的地方不会声称有。

## 1. 飞轮元数据

一次接入归属一个轮次；同一轮可以分多次接入（`--limit` 分批、`--retry-failed` 补跑），
快照按 `round` 聚合 ledger 里的全部批次，后到的批会合并进同一份 `<round>.json`。
元数据有两个来源，批次内的 `flywheel.json` 优先于命令行：

```json
{
  "round": "r1",
  "policy_version": "v3",
  "collection_mode": "intervention",
  "intervention_of": "r0/ep42",
  "arm": "clean",
  "data_version": "sha1:8f21c3ab",
  "eval": {
    "set_fingerprint": "eval-42",
    "success_rate": 0.61,
    "n_episodes": 120,
    "ci95": [0.55, 0.67]
  },
  "train": {"seed": 3, "steps": 20000, "config_digest": "cfg-9"}
}
```

| 字段 | 含义 | 缺失时 |
|---|---|---|
| `round` | 轮次标识（如 r0、r1） | 记为 unknown，不推断 |
| `policy_version` | 本轮数据将喂给的策略版本 | 省略 |
| `collection_mode` | `teleop` / `autonomous` / `intervention` | 省略 |
| `intervention_of` | 干预数据针对的对象（如某轮某条 episode） | 省略 |
| `arm` | 实验臂：`clean` / `raw` / `repair_only` | 记为 `unknown`，报告里单列一桶 |
| `data_version` | 本轮数据的版本标识（建议用质检报告的 `dataset.fingerprint` 前缀） | 省略；`data_versions` 为空 |
| `eval` | 下游评测：`set_fingerprint` / `success_rate` / `n_episodes` / `ci95` | 省略；报告里 `eval` 为 null |
| `train` | 训练配方：`seed` / `steps` / `config_digest` | 省略；报告里 `train` 为 null |

`arm` 与 `data_version` 是文本字段；`eval` / `train` 是嵌套对象，按白名单收键、按类型收值——类型不对整键丢弃，不把 `"0.61"` 和 `0.61` 混进同一列（下一轮做减法时会崩在没人看的地方）。同轮接入多批时，`eval` / `train` **按实验臂各取第一条非空**并记下来源批，不做平均；顶层 `flywheel_report.json.eval` 只在整轮只有一个臂时给出，双臂（`clean` / `raw`）并存时为 `null`——把两臂的数压成一条，正是对照组最容易被毁掉的地方，所以宁可留空。

`delta` 只比较数据侧计数（批次 / 集数 / 帧数 / status / disposition）。下游指标是轮次级绝对值，跨轮相减没有意义，所以不进 `delta`；要画收敛曲线请读 `flywheel/<round>.json`，并按臂取 `arms.<arm>.eval`，同时确认那个字段里钉住了 `eval.set_fingerprint` 与 `train.config_digest`——否则两轮的数不可比。

这些字段只写入 ledger、飞轮报告与数据卡片，**不参与**分类规则、内容指纹和退出码。旧批次不带任何字段也能照常处理。

产物：

- `ingest_work/ingest_ledger.jsonl`：每批一行，含 `flywheel` 字段；
- `ingest_work/<批次>__<指纹>/flywheel.json`：批次级元数据副本，供卡片就近读取；
- `ingest_work/flywheel_report.json`：本轮构成（`arms` / `data_versions` / `by_mode` / 被纠正清单 / `eval` / `train`）与相对上一轮的增量；
- `ingest_work/flywheel/<round>.json`：每轮一份快照，画收敛曲线读这里。

```bash
python -m pipeline.ingest --inbox ./inbox --work ./ingest_work \
  --round r1 --policy-version v3 --collection-mode teleop \
  --arm clean --data-version sha1:8f21c3ab
```

`--arm` 建议只在两个臂上跑（`clean` 治理后 / `raw` 不治理），`--data-version` 直接抄质检报告里的
`dataset.fingerprint` 前缀——这两件事写进产物之后，两轮之间才有「同数据、不同策略」的可比性，
而不是靠目录名回忆。下游指标在训练与评测跑完后回填到该轮的 `flywheel.json`（或下一次接入时的同名文件），
`flywheel_report.json` 的 `eval` / `train` 就是它的聚合结果。

版本快照也可以绑定轮次，事后能查「这批清洗后的数据对应哪一版策略」：

```bash
python -m pipeline.versions --dataset_path data/cleaned commit \
  --note "r1 清洗后" --round r1 --policy-version v3
```

## 2. 5 分钟演示

前置：`pip install -e .[dev]`，并确保 `ffmpeg / ffprobe` 在 PATH 里。全程 CPU，不需要真机。

**第 1 步（60 秒）：造一份带脏数据的演示集并跑质检**

```bash
python tools/make_demo_dataset.py --output demo_dataset
python main.py --dataset_path demo_dataset --output_dir outputs/demo \
  --skip-plots --no-cli
```

看点：报告里的四档处置（keep / repair / review / drop）、复核队列 `outputs/demo/review_queue.csv`。

**第 2 步（60 秒）：人工复核回灌**

编辑复核队列，给一条 `review` 填上 `reviewer_disposition`（`keep` 或 `drop`），另存为 `outputs/demo/overrides.csv`：

```bash
python main.py --dataset_path demo_dataset --output_dir outputs/demo_override \
  --overrides outputs/demo/overrides.csv --skip-plots --no-cli
```

看点：`intermediate/03_dispositions.json` 里该条 `source` 变为 `override`，统计随之变化。

**第 3 步（60 秒）：作为回流批入队**

```bash
mkdir -p inbox
cp -r demo_dataset inbox/r0_demo        # Windows: robocopy demo_dataset inbox\r0_demo /E
python -m pipeline.ingest --inbox ./inbox --work ./ingest_work \
  --round r0 --policy-version v0 --collection-mode teleop
python -m pipeline.ingest --inbox ./inbox --work ./ingest_work --status
```

看点：`queue/<状态>/<指纹>.json`、append-only ledger、批次指纹幂等（重复投递会跳过）。

**第 4 步（60 秒）：一轮干预数据，看飞轮报告**

```bash
python tools/make_demo_dataset.py --output demo_r1 --seed 8
cp -r demo_r1 inbox/r1_intervention
printf '{"round":"r1","policy_version":"v1","collection_mode":"intervention","intervention_of":"r0/ep11"}' \
  > inbox/r1_intervention/flywheel.json        # Windows: 用编辑器写入同样内容
python -m pipeline.ingest --inbox ./inbox --work ./ingest_work
```

看点：`ingest_work/flywheel_report.json` 的 `by_mode`、`interventions`、`previous` 与 `delta`。

**第 5 步（60 秒）：卡片与版本，回滚只出计划**

```bash
python -m pipeline.card \
  --report ingest_work/r1_intervention__*/quality_report.json \
  --out ingest_work/r1_intervention__*/DATASET_CARD.md
python -m pipeline.versions --dataset_path demo_r1 commit \
  --note "r1 清洗后" --round r1 --policy-version v1
python -m pipeline.versions --dataset_path demo_r1 log
python -m pipeline.versions --dataset_path demo_r1 restore --version <上一条版本 id>
```

看点：卡片里的「数据飞轮」一节；回滚默认只打印 plan，加 `--apply` 才写盘。

## 3. Linux 部署

**依赖**：Python 3.10–3.12、`ffmpeg/ffprobe`；质检与清洗是 CPU 任务，不需要 GPU。源数据目录只读，产物全部落到 `--work`。

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
which ffprobe || sudo apt-get install -y ffmpeg
```

**目录约定**（示例）：

```
/data/inbox/<批次>/            # 只读投递区，每个子目录一份完整 LeRobot 数据集
/data/ingest_work/             # 报告、队列、ledger、飞轮报告
/var/log/lerobot/              # 定时任务日志
```

**定时接入（cron）**：每 15 分钟扫一次收件箱，失败批自动重试；退出码 6 表示本轮有失败批。

```cron
# /etc/cron.d/lerobot-ingest
*/15 * * * * datacollector cd /opt/lerobot-data-quality && \
  PYTHONIOENCODING=utf-8 .venv/bin/python -m pipeline.ingest \
  --inbox /data/inbox --work /data/ingest_work --retry-failed \
  >> /var/log/lerobot/ingest.log 2>&1
```

需要按轮次区分时，把 `--round` 换成日期或发布号（例如 `--round r$(date +\%Y\%m\%d)`；cron 里 `%` 要转义）。批内 `flywheel.json` 仍然优先。

**常驻接入（替代 cron）**：外部调度器换成自己按间隔扫描：

```bash
python -m pipeline.ingest --inbox /data/inbox --work /data/ingest_work \
  --round r$(date +%Y%m%d) --watch --interval 60
```

常驻模式下只处理「两次扫描指纹一致」的批次——批次目录是边拷贝边出现的，接进半截批次会让真实数据到达后因「已定论」被跳过。代价是第一轮只登记不处理（`--cycles 1` 即预扫描），`--cycles N` 可让进程跑 N 轮后自己退出。Ctrl-C / SIGTERM 会在当前批跑完后退出，退出码按累计失败批给出。

两种方式的分工：cron / systemd 不常驻、掉电自恢复，适合数据源不稳定的机器；`--watch` 少一层调度、批次到达即处理，适合常驻容器（systemd 用常驻时把 `Type=oneshot` 改为 `simple`）。

**补数**：策略升级后要重判历史数据，用 `--replay-round <轮次>`，结论写进 `<轮次>-replay` 这个新轮次，原轮快照不动、补数轮以原轮为对比基准：

```bash
python -m pipeline.ingest --work /data/ingest_work --replay-round r20261215 --policy-version v4
```

它从 ledger 取该轮的批次目录（不需要收件箱），源目录已被清理的批次会记成 rejected 并注明「补数源不可用」。补数与 `--watch` 互斥：先补数追平，再启动常驻。

**systemd（替代 cron）**：

```ini
# /etc/systemd/system/lerobot-ingest.service
[Unit]
Description=LeRobot data quality ingest
After=network.target

[Service]
Type=oneshot
User=datacollector
WorkingDirectory=/opt/lerobot-data-quality
Environment=PYTHONIOENCODING=utf-8
ExecStart=/opt/lerobot-data-quality/.venv/bin/python -m pipeline.ingest \
  --inbox /data/inbox --work /data/ingest_work --retry-failed
```

```ini
# /etc/systemd/system/lerobot-ingest.timer
[Unit]
Description=Run LeRobot ingest every 15 minutes

[Timer]
OnBootSec=5min
OnUnitActiveSec=15min

[Install]
WantedBy=timers.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now lerobot-ingest.timer
journalctl -u lerobot-ingest.service -n 100
```

**日志轮转**：cron 方案用 logrotate 即可；systemd 方案走 journald。单批流水线日志在 `ingest_work/<批次>__<指纹>/ingest_pipeline.log`，保留策略按数据合规要求自行设置。

**运维注意**：

- `--work`、`--ledger`、`--queue` 都不能放在 inbox 内，否则产物会被当成新批次（工具会直接拒绝）；
- 默认只出报告与复核队列，`accepted` 不代表已清洗；训练前请对目标批次再跑一次清洗或 `precheck`；
- 有 `drop` / `review` 的批进入 `needs_review`，需要人工处理后再用 `--force` 重跑；
- 全流程不需要遥操作设备或机器人连接，部署可完全离线（数据集已在本地磁盘）。
