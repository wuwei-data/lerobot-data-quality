# 数据血缘

## 问题

项目每个阶段只写自己的文件，模块之间没有数据库外键。「这份 `cleaned_dataset` 是哪次运行、从哪个原始数据集、哪一版快照来的」原来只能靠目录名和文件时间猜。

血缘层把这件事固定成一张节点表和一张边表：可以 SQL 查，也可以渲染成图。它不新增埋点，所有信息都来自已经在磁盘上的产物；产物在，血缘就能重建；产物没了，血缘会报断链，而不是静默漏一条。

## 链路

```mermaid
flowchart LR
  batch[["采集批次"]] -->|接入| ds[("数据集")]
  ds -->|质检| run("质检运行")
  run -->|产出| report["质检报告"]
  run -->|产出| review["复核队列"]
  run -->|产出| cleaned["清洗产物"]
  ds -->|快照| v1{{"版本快照 v1"}}
  v1 -->|派生| v2{{"版本快照 v2"}}
  round(["飞轮轮次"]) -->|包含| batch
```

方向统一为上游指向下游，边的名字就是动词。

## 节点来源

| 节点 | 数据来源 | 去重键 |
|---|---|---|
| 采集批次 | `**/*ledger*.jsonl` 的 `fingerprint` | 批次指纹 |
| 数据集 | 各产物 JSON 里的 `dataset_path` / `dataset.path` | 规范化绝对路径 + 报告里的内容指纹；没有指纹时退回路径 |
| 质检运行 | `**/run_summary.json` | `run_id`；缺失时退回输出目录 |
| 质检报告 | `**/quality_report*.json` | 规范化路径 |
| 复核队列 | `run_summary.reports.review_queue` | 规范化路径 |
| 清洗产物 | `run_summary.reports.cleaned_dataset` | 规范化路径 |
| 版本快照 | `**/.lrdq/versions/*.json` | 数据集路径 + `version_id` |
| 飞轮轮次 | `**/flywheel_report.json`、`**/flywheel/*.json` | 轮次标识 |

关系只有八种：`接入`、`质检`、`触发`、`产出`、`快照`、`派生`、`包含`、`质检结果`。`质检结果` 只在报告找不到上游运行时才出现，用来保留最小可追溯性。

## 用法

```bash
# 终端速览：节点/边分布 + 两个缺口明细
python -m pipeline.lineage --outputs outputs

# 画图：超过 --max-nodes 时按度数保留主干，并显式标注截断
python -m pipeline.lineage --outputs outputs --format mermaid --out reports/lineage.md

# 机器消费：节点表 + 边表 + 统计
python -m pipeline.lineage --outputs outputs ingest_work --format json
```

`--dataset` 传入数据集目录时会额外读取它的 `.lrdq` 版本库，用于补齐快照和父子派生关系。

终端输出长这样：

```
血缘图：175 个节点 / 160 条边
  节点   清洗产物 28  数据集 16  质检报告 44  复核队列 43  质检运行 40  版本快照 4
  关系   产出 114  快照 4  派生 1  质检 40  质检结果 1
断链   0 个节点指向的路径已不存在
孤立   0 个产物没有上游运行记录
```

## SQL 检索

catalog 会把节点和边注册成 `lineage_nodes` / `lineage_edges` 两个只读视图：

```bash
lerobot-data-quality-catalog --outputs outputs --sql \
  "select s.label as upstream, e.relation, d.label as downstream
     from lineage_edges e
     join lineage_nodes s on s.node_id = e.src
     join lineage_nodes d on d.node_id = e.dst
    where e.relation = '质检'"
```

`attrs` 是各类节点不统一的字段，压平成 JSON 字符串放在 `attrs_json` 里，需要时用 `json_extract_string(attrs_json, '$.status')` 取。常用字段另外单独留了列：`node_id`、`kind`、`label`、`path`、`exists`。

两个能直接变成工单的查询：

```sql
-- 哪些数据集被搬走或删掉了（路径不存在）
select kind, label, path from lineage_nodes where exists = false;

-- 哪些清洗产物找不到上游运行（运行记录丢了）
select d.label, d.path from lineage_nodes d
 where d.kind = 'cleaned'
   and not exists (select 1 from lineage_edges e where e.dst = d.node_id);
```

## 两个缺口指标

| 指标 | 含义 | 处置方向 |
|---|---|---|
| 断链 | 节点记录的路径已不存在 | 数据被搬走或删除，去确认存储 |
| 孤立 | 产物没有任何上游，连数据集路径都没有 | 运行记录丢失，查产物是怎么产生的 |
| 身份冲突 | 同一路径在不同运行里观察到多个内容指纹 | 数据被覆盖写过；图已按内容拆成多个数据集节点，需确认旧结论是否还成立 |

前两者都表示「血缘断了」，但一个指向存储、一个指向记录；身份冲突不是断链，而是「同一个路径放过不同内容」，需要人判断旧结论是否还成立。

## 实现要点

**产物节点按规范化绝对路径去重。** 同一份报告会被三个来源提到：`run_summary.reports`、报告自身的 glob 扫描、ledger 的 `report` 字段。去重键统一走 `Path.resolve()` 加 `os.path.normcase`，否则 Windows 上 `G:/data` 和 `g:\data` 会变成两个数据集。

**数据集节点按「路径 + 内容指纹」去重。** 只用路径会撒谎：同一路径被下一次运行覆盖内容后，两个数据集会合并成一个节点，图上看起来「旧运行也用上了新内容」。指纹取自各次运行自己的 `quality_report.dataset.fingerprint`，构建前先预扫描全部报告建立「报告路径 → 指纹」映射——因为 `run_summary` 里只有路径、没有指纹。内容变了就拆成两个节点，并在 `stats.dataset_identity_conflicts` 里计数；只有在完全拿不到指纹时（旧产物、版本快照）才退回路径身份，并在节点 `attrs.identity` 里标成 `path`，让复核者看得见依据。

**ledger 与 run_summary 共用一个运行节点。** ledger 里只有 `output_dir`，run_summary 里只有 `run_id`。两边各自建节点的话，一次运行会变成两个，「批次→运行」和「数据集→运行」就接不上。构建器里维护了一张「输出目录 → 运行节点 id」的索引来解决这件事。

**不在已有路径上补三角形。** 数据集已经有「→运行→报告」这条路径，报告扫描就不再补一条「数据集→报告」；同一件事说两遍会让下游 join 重复计数。

**遍历要剪枝。** 输出目录通常就在仓库里，`Path.glob("**/xxx")` 会走进 `.venv`、`.git`、`node_modules`。这里用 `os.walk` 在下降前剪掉这些目录，代价从「和仓库大小成正比」变成「和产物大小成正比」。

## 边界

- 只识别上表列出的产物文件名与字段。自定义输出目录结构需要在 `pipeline/lineage.py` 的 `REPORT_KINDS` 里补映射。
- 记录里的相对路径按当前工作目录解析。跨目录运行时，血缘可能把同一个文件认成两个节点，建议在产物所在的根目录执行。
- 数据集指纹含 parquet 的 `mtime`，重新拷贝同一份数据也会变化。这会把一份数据拆成两个节点——**宁可分裂，不可合并**：分裂是可见噪声，合并是静默撒谎。
- 版本库只从 `--dataset` 指定的目录和输出目录内的 `.lrdq` 读取，不会全盘搜索。
- 图只是渲染方式。节点表和边表才是产物，`--format json` 输出的就是它们。
