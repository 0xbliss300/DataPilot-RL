<h1 align="center">DataPilot-RL</h1>

<p align="center"><strong>面向电商分析的 Text-to-SQL 多快照评测与强化学习研究项目</strong></p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href="src/datapilot/executor.py"><img src="https://img.shields.io/badge/SQLite-read--only-003B57?logo=sqlite&logoColor=white" alt="SQLite 只读执行" /></a>
  <a href="reports/d2.md"><img src="https://img.shields.io/badge/Base-Qwen2.5--Coder--1.5B-6554C0" alt="Qwen2.5-Coder-1.5B" /></a>
</p>

<p align="center">
  <a href="#评测演示">评测演示</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#项目结构">项目结构</a> ·
  <a href="#工作原理">工作原理</a> ·
  <a href="#数据与基线">数据与基线</a> ·
  <a href="#开发路线">开发路线</a>
</p>

**一条 SQL 在今天的订单库里算对了，明天多出一笔退款，它还能算对吗？**

DataPilot-RL 用多份表结构相同、业务数据不同的 SQLite 数据库检验同一条 SQL。你可以查看每份快照的执行结果，找出让查询出错的数据变化，再把各份结果合成一个可用于强化学习的奖励。

目前可以在 CPU 上运行退款案例、构建合成题库和评测已有 SQL，也可以在 CUDA 环境中运行 Qwen 基线。[首次开发集评测](reports/d2.md)已经完成，LoRA SFT 已完成训练前检查，尚未训练。GRPO 已完成奖励预检。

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

[两条查询与原始数据](data/fixtures/sales.py) · [逐快照评分](reports/d1-results.json) · [更多业务反例](data/fixtures/pairs.py)

## 快速开始

### 在 CPU 上复现退款案例

使用 Python 3.11 和 Conda，无需模型权重、GPU 或 API 密钥。以下命令从克隆仓库开始，已有项目和环境时可直接运行最后一行。

```bash
git clone https://github.com/0xbliss300/DataPilot-RL.git
cd DataPilot-RL
conda create -n datapilot-rl python=3.11 -y
conda activate datapilot-rl
python -m pip install -e .
python -X utf8 -m data.fixtures.verify
```

输出为 JSON。查看 `scores.A.scores` 和 `scores.B.scores`，预期分别为 `[0, 1, 0]` 和 `[1, 1, 1]`。

### 核对题库并运行测试

在仓库根目录运行。生成器根据固定种子重建数据，若新内容与已冻结的清单不同，会停止并提示差异。

```bash
python -X utf8 -m datapilot.dataset
python -X utf8 -m unittest discover -s tests -v
```

[测试集](tests/)覆盖只读执行、空结果、重复行、金额精度、快照评分和数据划分。标准 SQL 的结果还会与[独立 Python 聚合结果](tests/test_dataset.py)核对。

## 项目结构

```text
DataPilot-RL/
├── configs/
│   ├── sft.yaml              # LoRA 超参数、长度与小样本配置
│   └── study.yaml            # 实验分组、随机种子、生成预算与训练步数规则
├── contracts/v1/             # SQL 生成接口的 JSON Schema 与请求、响应、错误样例
├── data/
│   ├── fixtures/             # 退款案例、反例、探针与快照登记
│   └── manifests/            # 冻结的题目、模板、种子和结果摘要
│       ├── train.jsonl       # 训练示范及 GRPO 采样标记
│       ├── dev.jsonl         # 开发集 SQL 题与澄清题
│       ├── test.jsonl        # 独立测试集
│       └── challenge.jsonl   # 关联与聚合挑战集
├── src/datapilot/
│   ├── dataset.py            # 生成题目、重建 SQLite 快照
│   ├── benchmark.py          # 校验清单摘要、预测版本、提示与解码设置
│   ├── sft/                  # 监督微调
│   │   ├── sft_data.py       # 训练集分词、监督标签和重复样本检查
│   │   └── train_sft.py      # LoRA SFT 预检与显式训练入口
│   ├── grpo/                 # 强化学习准备
│   │   ├── preflight.py      # 按模板抽样并生成候选
│   │   └── reward_audit.py   # 同批候选双评分与混合组统计
│   ├── prompts.py            # 组织问题、表结构和业务口径
│   ├── model.py              # 加载本地 Qwen 权重，逐题生成 SQL
│   ├── executor.py           # 检查查询并限制 SQLite 执行权限与资源
│   ├── compare.py            # 按题目规则比较查询结果
│   ├── reward.py             # 合并多份快照的得分，保留失败原因
│   └── evaluate.py           # 回放开发集输出，计算首次执行准确率
├── tests/                    # 单元测试、回归测试与数据核对
├── reports/
│   ├── d1-results.json       # 固定查询的逐快照结果
│   ├── base-dev.jsonl        # 保留 d2-v1 历史基线
│   ├── base-dev-d2-v2.jsonl  # 当前开发集原始 SQL 与双快照判分
│   └── d2.md                 # 基线环境、失败分析与实验范围
├── artifacts/                # 本地模型和推理输出，Git 忽略
├── pyproject.toml            # Python 包与评测依赖
└── README.md
```

## 工作原理

```mermaid
flowchart LR
    A[问题、表结构与业务口径] --> B[模型生成一条 SQL]
    B --> C[只读执行器]
    D[按种子重建的多份快照] --> C
    C --> E[逐份比较结果]
    F[离线标准结果] --> E
    E --> G[逐题报告与失败原因]
    E --> H[多快照奖励]
```

**输入与答案分离。** [提示构造器](src/datapilot/prompts.py)只向模型提供问题、方言、表结构、字段关系和业务规则。标准 SQL 与快照摘要留在离线评测侧。

**按业务结果判分。** [比较器](src/datapilot/compare.py)允许不同写法产生相同结果。无序题保留重复行的出现次数，排名题检查顺序，空结果也检查列数。金额按整数分比较，比率可以指定容差。

**区分查询错误和评测故障。** [评分器](src/datapilot/reward.py)记录每份快照的得分与原因，最终取最低分。如果标准结果损坏或数据库不可用，评测中断，避免把环境故障记为模型答错。

### 执行边界

[执行器](src/datapilot/executor.py)通过 SQLGlot 检查单条查询，限制可访问的表、列和函数。生成的 SQL 在独立进程中只读访问文件快照，并受超时、行数和字节数限制。内存库只运行预先登记的固定查询。

项目目前使用本地合成数据。有限快照只能检验已覆盖的场景。接入真实业务库前，还需配置最小权限、操作系统级资源隔离和业务复核。

## 数据与基线

题库使用订单、订单明细、商品和退款四张表。退款只能追溯到订单，因此题库不要求把退款分摊到商品品类。各集合按模板和种子分开，共有 **82 个模板族、900 道 SQL 题、10 道澄清题、2,120 个快照实例**。

| 集合                                    |       规模 | 用途                                      |
| --------------------------------------- | ---------: | ----------------------------------------- |
| [训练集](data/manifests/train.jsonl)     |     480 道 | 40 个模板族，SFT 示范，其中 160 道标记为 GRPO 采样题 |
| [开发集](data/manifests/dev.jsonl)       | 100 + 10 道 | 10 个模板族用于评测，10 道澄清题单独保留  |
| [独立测试集](data/manifests/test.jsonl)  |     120 道 | 评估训练未见的 12 个模板族                |
| [挑战集](data/manifests/challenge.jsonl) |     200 道 | 20 个关联与聚合陷阱模板族，每族 10 道，单独报告 |

### Qwen 开发集结果（d2-v2）

**首次双快照 EX 为 13/100。** 只看单笔退款快照有 23 题通过，另 10 题在多笔退款时把单笔金额和整单累计金额混淆。这 10 题来自同一模板。[实验报告](reports/d2-v2.md)列出各模板成绩和适用范围，[逐题记录](reports/base-dev-d2-v2.jsonl)保留原始 SQL。

在 datapilot-rl 环境运行 `python -X utf8 -m datapilot.evaluate --replay`，可从逐题记录重新执行并核对结果，无需下载模型。使用本地 Qwen 分词器时，在下方配置好的 llm 环境运行 `python -X utf8 -m datapilot.sft.sft_data`，可检查训练标签与样本长度。480 条示范中有 472 对不同问答，原始样本频次已保留。

### Qwen 开发集结果（d2-v1 历史基线）

[Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) 在早期 `d2-v1` 开发集（25 道 SQL 题）上每题只生成一次，不进行错误修复。单笔退款和拆分退款两份快照都匹配才算答对。首次执行准确率（EX）为 **5/25，即 20%**。两版题目和模板分布不同，不能用分数差衡量模型提升。

| 题型     | 通过 | 逐题复核发现                                   |
| -------- | ---: | ---------------------------------------------- |
| 单表查询 |  5/5 | 额外关联了明细表，按订单去重后结果正确         |
| 聚合     |  0/5 | 引用了明细表中不存在的 `cents` 列            |
| 关联     |  0/5 | 把订单表主键 `id` 写成了 `order_id`        |
| 日期     |  0/5 | 把快照截止日 4 月 30 日当成了题目要求的 3 月底 |
| 退款     |  0/5 | 同一层嵌套 `SUM`，且内连接会丢掉无退款订单   |

这 25 道题来自 5 个模板族，共用一套表结构。成绩仅反映本项目的合成开发集，跨库表现尚未评估。[逐题输出](reports/base-dev.jsonl)保留了原始 SQL、生成耗时、Token 数量及每份快照的判分结果。

<details>
<summary>从 d2-v2 逐题报告重算 EX，无需模型</summary>

```bash
python -X utf8 -c "import json,pathlib; rows=[json.loads(s) for s in pathlib.Path('reports/base-dev-d2-v2.jsonl').read_text(encoding='utf8').splitlines()]; print(sum(r['ex'] for r in rows)/len(rows))"
```

</details>

<details>
<summary>在本地 CUDA 环境重新生成并评测 SQL</summary>

以下命令适用于 Windows CMD。推理环境 `llm` 使用 PyTorch 2.9.0+cu130 和 Transformers 4.57.1。请按[基线记录](reports/d2.md)中的模型版本准备权重、配置和分词器，放到 `artifacts/base/`。推理脚本会核对权重摘要。

```cmd
conda activate llm
set PYTHONPATH=%CD%\src
python -X utf8 -m datapilot.model --resume
conda activate datapilot-rl
python -X utf8 -m datapilot.evaluate --output reports/local-dev.jsonl
```

推理结果保存在 `artifacts/base-outputs-d2-v2.jsonl`。加上 `--resume` 时先校验已完成的记录，再从下一题继续。默认不覆盖已有预测或报告。重新评分时用 `--output` 指定尚不存在的文件。使用 `--workers 3` 可并发评测三道题。普通 CPU 回放无需 PyTorch，推理和训练数据检查需要 Transformers 和 PyYAML。

</details>

## 训练前奖励预检

Base 在 20 个训练模板族各抽一题，每题采样 4 条 SQL。双快照判分后，10 组有正负奖励，10 组全错。[预检报告](reports/p0-d2-v2.md)包含 4 条分歧、5 组控制反例及重复样本权重分析。此实验只做离线评分。

在仓库根目录用 datapilot-rl 环境复核已保存的 80 条候选，无需 GPU。

```bash
python -X utf8 -m datapilot.grpo.reward_audit --replay --workers 3
```

如需从头生成，使用已配置本地权重和 src 路径的 llm 环境执行 `python -X utf8 -m datapilot.grpo.preflight`。原始输出写入 artifacts/base-preflight-d2-v2.jsonl。切回 datapilot-rl 后执行 `python -X utf8 -m datapilot.grpo.reward_audit --workers 3` 生成报告。两个入口均拒绝覆盖已有文件，独立复现实验请使用单独的工作副本并保留原始报告。

## LoRA SFT

[训练入口](src/datapilot/sft/train_sft.py)使用 TRL SFTTrainer 和 PEFT，训练依赖单独列在 [pyproject.toml](pyproject.toml) 的 sft 可选组。使用已配置的 llm 环境，或在独立环境中准备与 CUDA 匹配的 PyTorch 2.9.0 后运行 `python -m pip install -e ".[sft]"`。本地基座及分词器放在 artifacts/base。

以下 PowerShell 命令只做离线预检，不创建训练目录。

```powershell
conda activate llm
$env:PYTHONPATH = "$PWD\src"
python -X utf8 -m datapilot.sft.train_sft
```

默认校验冻结版本、权重摘要、目标层维度、分词结果和标签边界。480 条示范最长 292 个 token，[配置](configs/sft.yaml)上限为 512。超长会报错。提示与右侧填充的标签均为 -100，损失只覆盖 SQL 及结束标记。

| 显式训练选项 | 样本与轮数 | 独立输出目录 |
|---|---|---|
| `--train smoke` | 固定种子抽取 16 个训练模板各一题，重复 4 轮 | artifacts/sft-smoke-v1 |
| `--train full` | 480 条训练记录，1 轮 | artifacts/sft-v1 |

两种模式分别从原始基座启动，要求单张支持 BF16 的 CUDA 显卡。使用 q_proj、v_proj，秩 8，alpha 16，学习率 0.0001，微批 1，累积 8 次。先检查小样本损失和梯度，再决定是否全量训练。已有输出目录会触发报错。

训练成功后保存 LoRA 适配器、分词器和 training.json，记录题号、配置、损失、梯度范数、更新步数、耗时及峰值显存。当前仅完成预检。适配器重载和开发集 EX 需要在训练后单独验证。

## 开发路线

| 阶段          | 状态   | 目标                                                       |
| ------------- | ------ | ---------------------------------------------------------- |
| 多快照评测    | 已完成 | 用固定查询验证重复关联、连接丢行、月份边界和等额误去重     |
| 数据与基线    | 已完成 | 冻结数据划分，记录原始模型的逐题表现                       |
| 监督微调      | 代码已写，待训练 | 使用 LoRA 微调 Qwen，重载权重后复测开发集                  |
| GRPO 对照实验 | 计划中 | 从同一份 SFT 权重出发，比较单快照和多快照奖励对模型的影响  |
| 服务与应用    | 计划中 | 提供 SQL 生成服务，接入 DataPilot-Agent 并完成真实会话验证 |

[实验配置](configs/study.yaml)预先约定了对照组、生成预算和检查点选择规则。后续实验将同时观察两件事：多快照能过滤多少碰巧答对的 SQL，以及更严格的判分会让多少组训练候选全部得零分。
