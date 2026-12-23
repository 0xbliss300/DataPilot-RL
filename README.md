<h1 align="center">DataPilot-RL</h1>

<p align="center"><strong>面向电商分析的 Text-to-SQL 多快照评测与强化学习研究项目</strong></p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href="src/datapilot/executor.py"><img src="https://img.shields.io/badge/SQLite-read--only-003B57?logo=sqlite&logoColor=white" alt="SQLite 只读执行" /></a>
  <a href="src/datapilot/model.py"><img src="https://img.shields.io/badge/Base-Qwen2.5--Coder--1.5B-6554C0" alt="Qwen2.5-Coder-1.5B" /></a>
</p>

<p align="center">
  <a href="#实验结果">实验结果</a> ·
  <a href="#评测演示">评测演示</a> ·
  <a href="#工作原理">工作原理</a> ·
  <a href="#数据集">数据集</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#项目结构">项目结构</a>
</p>

DataPilot-RL 研究如何判断语言模型生成的 SQL 是否符合电商业务口径。例如，一笔退款拆成两次到账后，订单净销售额应该保持不变。只在单笔退款的数据上测试，可能会漏掉重复计算订单金额的错误。

项目使用合成的订单、商品和退款数据，在多份结构相同、数据不同的 SQLite 快照上执行同一条 SQL。每份快照都得到正确结果时，查询才能获得奖励。项目已实现多快照评测、LoRA 监督微调（SFT）和 GRPO 训练前的奖励分析。

## 实验结果

**Qwen2.5-Coder-1.5B-Instruct 在 100 道开发集 SQL 题上的双快照执行准确率（EX）从 13% 提升至 90%。** 每题使用贪心解码生成一次 SQL，分别在单笔退款和拆分退款快照上执行。两次结果均正确才计为答对。

| 模型 | 训练样本 | 训练轮次 | 开发集 EX |
|---|---:|---:|---:|
| 原始基座 | 0 | — | 13/100 |
| LoRA SFT | 480 | 4 | 83/100 |
| LoRA SFT | 1,200 | 1 | 80/100 |
| **LoRA SFT** | **1,200** | **2** | **90/100** |
| LoRA SFT | 1,200 | 3 | 80/100 |
| LoRA SFT | 1,200 | 4 | 80/100 |

**训练轮次如何影响结果？** 在 1,200 条样本上训练时，第 2 轮答对了第 1 轮漏掉的全部 10 道分类销量题。第 3 轮起，10 道日期去重题从全对变为全错。按开发集 EX 选出的第 2 轮仍有 10 道错题，全部涉及按订单汇总退款。独立测试集与挑战集尚未公布成绩。

**多快照能发现哪些错误？** 第 4 轮模型在单笔退款快照上答对 88 题，加入拆分退款快照后只有 80 题通过。例如，统计累计退款低于 440 分的订单时，逐笔筛选退款金额会把两笔分别为 300 分和 200 分的退款都算进去。按订单汇总后，这笔订单的退款合计为 500 分，应当排除。

### GRPO 奖励分析

从训练集固定抽取 20 个模板族，每族选一道题，每题采样 4 条 SQL。若同题候选中既有正确答案也有错误答案，该组就有可供 GRPO 学习的奖励差异。

| 预检模型 | 单快照有奖励差异的组 | 双快照有奖励差异的组 | 两种评分结果不同的候选 |
|---|---:|---:|---:|
| 原始基座 | 12/20 | 10/20 | 4/80 |
| SFT（480 条，第 4 轮） | 0/20 | 0/20 | 0/80 |
| SFT（1,200 条，第 4 轮） | 0/20 | 0/20 | 0/80 |

两版第 4 轮模型均答对了全部 80 条候选。预留给 GRPO 的 160 道题都已用于 SFT，当前抽样结果只能说明这 20 组缺少奖励差异。第 2 轮模型尚未进行该项预检。后续将用与 SFT 隔离的训练题评估奖励差异，再比较单快照与多快照奖励对 GRPO 训练的影响。

## 评测演示

> 2025 年 3 月下单的订单，扣除全部成功退款后，净销售额是多少？

3 月有两笔订单，实付分别为 10,000 分和 5,000 分。第一笔订单先退了 1,000 分，又退了 500 分。正确净额是 **13,500 分**。

如果直接把订单表和退款表关联，第一笔订单会出现两行。两笔退款都扣对了，但 10,000 分的实付金额也被加了两次。把退款先按订单汇总，就能避免这次重复计算。

| 同一道题的三份快照               | 正确净额（分） | 查询 A · 直接关联 | 查询 B · 先汇总退款 |
| -------------------------------- | -------------: | -----------------: | -------------------: |
| 订单 1 退款两笔                  |         13,500 |             23,500 |               13,500 |
| 订单 1 只退款一笔                |         14,000 |             14,000 |               14,000 |
| 订单 1 退款两笔，订单 2 退款一笔 |         12,700 |             22,700 |               12,700 |
| **最终奖励**               |                |        **0** |          **1** |

只用第二份快照，两条查询都能得满分。加入另外两份后，查询 A 的重复计数问题就暴露了。**同一条 SQL 必须通过该题的全部快照，才能获得 1 分。**

<details>
<summary>查看查询 B 的完整 SQL</summary>

```sql
WITH r AS (
    SELECT order_id, SUM(cents) AS total
    FROM refunds
    GROUP BY order_id
)
SELECT SUM(o.paid_cents - COALESCE(r.total, 0))
FROM orders o
LEFT JOIN r ON o.id = r.order_id
WHERE o.day >= '2025-03-01' AND o.day < '2025-04-01';
```

`LEFT JOIN` 保留没有退款的订单，`COALESCE` 将缺失的退款金额按零处理。日期按下单日筛选，4 月 1 日的订单不计入 3 月。

</details>

[两条查询与原始数据](data/fixtures/sales.py) · [逐快照评分](data/fixtures/verify.py) · [更多业务反例](data/fixtures/pairs.py)

## 工作原理

```mermaid
flowchart LR
    A[问题、表结构与业务口径] --> B[模型生成一条 SQL]
    B --> C[只读执行器]
    D[按种子重建的多份快照] --> C
    C --> E[逐份比较结果]
    F[离线标准结果] --> E
    E --> G[逐题得分与失败原因]
    E --> H[多快照奖励]
```

**输入与答案分离。** [提示构造器](src/datapilot/prompts.py)只向模型提供问题、方言、表结构、字段关系和业务规则。标准 SQL 与快照摘要留在离线评测侧。

**按业务结果判分。** [比较器](src/datapilot/compare.py)允许不同写法产生相同结果。无序题保留重复行的出现次数，排名题检查顺序，空结果也检查列数。金额按整数分比较，比率可以指定容差。

**区分查询错误和评测故障。** [评分器](src/datapilot/reward.py)记录每份快照的得分与原因，最终取最低分。如果标准结果损坏或数据库不可用，评测中断，避免把环境故障记为模型答错。

### 执行边界

[执行器](src/datapilot/executor.py)通过 SQLGlot 检查单条查询，限制可访问的表、列和函数。生成的 SQL 在独立进程中只读访问文件快照，并受超时、行数和字节数限制。内存库只运行预先登记的固定查询。

项目目前使用本地合成数据。有限快照只能检验已覆盖的场景。接入真实业务库前，还需配置最小权限、操作系统级资源隔离和业务复核。

## 数据集

题库覆盖订单、订单明细、商品和退款四张表。金额使用整数分，退款记录关联到订单。各集合按模板族划分，共有 142 个模板族、1,620 道 SQL 题和 10 道澄清题。

| 集合 | SQL 题数 | 模板族 | 用途 |
|---|---:|---:|---|
| [训练集](data/manifests/train.jsonl) | 1,200 | 100 | 监督微调，其中 160 题带有 GRPO 采样标记 |
| [开发集](data/manifests/dev.jsonl) | 100 | 10 | 比较训练轮次，另有 10 道澄清题单独保留 |
| [独立测试集](data/manifests/test.jsonl) | 120 | 12 | 评估未见模板上的执行准确率 |
| [挑战集](data/manifests/challenge.jsonl) | 200 | 20 | 单独评估关联、去重与聚合问题 |

[数据生成器](src/datapilot/dataset.py)根据固定种子重建快照。[基准校验模块](src/datapilot/benchmark.py)核对清单摘要、模型版本、提示和解码参数，防止不同实验混用预测结果。

## 快速开始

使用 Python 3.11 或更高版本。以下示例可在 CPU 上运行，无需模型权重或 API 密钥。

```bash
git clone https://github.com/0xbliss300/DataPilot-RL.git
cd DataPilot-RL
python -m pip install -e .
python -X utf8 -m data.fixtures.verify
```

输出的 JSON 中，查询 A 的 `scores.A.scores` 为 `[0, 1, 0]`，查询 B 的 `scores.B.scores` 为 `[1, 1, 1]`。输出还包括连接丢行、月份边界和等额订单误去重等反例。

在仓库根目录运行回归测试：

```bash
python -X utf8 -m unittest discover -s tests -v
```

模型推理与微调需要本地 Qwen 权重和 CUDA 环境。模型依赖见 [pyproject.toml](pyproject.toml) 的 `sft` 可选依赖。仓库不包含模型权重和本地实验输出。

## 项目结构

| 模块 | 主要职责 |
|---|---|
| [实验配置](configs/study.yaml) · [LoRA 配置](configs/sft.yaml) | 固定数据划分、采样预算、随机种子与训练超参数 |
| [业务反例](data/fixtures/) · [数据清单](data/manifests/) | 提供可复现的查询案例、题目和快照摘要 |
| [提示构造](src/datapilot/prompts.py) · [模型推理](src/datapilot/model.py) | 组织表结构与业务规则，加载基座和 LoRA 适配器 |
| [只读执行](src/datapilot/executor.py) · [结果比较](src/datapilot/compare.py) · [评测](src/datapilot/evaluate.py) | 执行候选 SQL，记录各快照结果、错误类型和 EX |
| [监督微调](src/datapilot/sft/train_sft.py) · [逐轮评测](src/datapilot/sft/eval_epochs.py) | 训练 LoRA，保存每轮权重，独立重载并比较开发集表现 |
| [候选采样](src/datapilot/grpo/preflight.py) · [奖励分析](src/datapilot/grpo/reward_audit.py) | 在同一批候选上比较单快照与多快照奖励 |
| [接口契约](contracts/v1/) · [测试](tests/) | 定义请求、响应与错误格式，验证业务规则和执行边界 |
