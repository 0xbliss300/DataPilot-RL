<h1 align="center">DataPilot-RL</h1>

<p align="center"><strong>面向电商分析的 Text-to-SQL 多快照评测与强化学习研究项目</strong></p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href="src/datapilot/executor.py"><img src="https://img.shields.io/badge/SQLite-read--only-003B57?logo=sqlite&logoColor=white" alt="SQLite 只读执行" /></a>
  <a href="src/datapilot/model.py"><img src="https://img.shields.io/badge/Base-Qwen2.5--Coder--1.5B-6554C0" alt="Qwen2.5-Coder-1.5B" /></a>
</p>

<p align="center">
  <a href="#评测演示">评测演示</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#项目结构">项目结构</a> ·
  <a href="#工作原理">工作原理</a> ·
  <a href="#数据与基线">数据与基线</a> ·
  <a href="#训练与评测命令">训练与评测命令</a> ·
  <a href="#开发路线">开发路线</a>
</p>

**一条 SQL 在今天的订单库里算对了，明天多出一笔退款，它还能算对吗？**

DataPilot-RL 用多份表结构相同、业务数据不同的 SQLite 数据库检验同一条 SQL。你可以查看每份快照的执行结果，找出让查询出错的数据变化，再把各份结果合成一个可用于强化学习的奖励。

可以在 CPU 上运行退款案例、构建合成题库和评测已有 SQL，也可以在 CUDA 环境中运行 Qwen 基线、LoRA 微调和训练前奖励预检。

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

仅需升级训练集清单并保持 `dev.jsonl`、`test.jsonl`、`challenge.jsonl` 冻结不变时，可使用：

```bash
python -X utf8 -m datapilot.dataset --rebuild-train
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
│   │   ├── train_sft.py      # LoRA SFT 预检与显式训练入口
│   │   └── eval_sft.py       # 重载全量适配器，生成并评测开发集 SQL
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
    E --> G[逐题得分与失败原因]
    E --> H[多快照奖励]
```

**输入与答案分离。** [提示构造器](src/datapilot/prompts.py)只向模型提供问题、方言、表结构、字段关系和业务规则。标准 SQL 与快照摘要留在离线评测侧。

**按业务结果判分。** [比较器](src/datapilot/compare.py)允许不同写法产生相同结果。无序题保留重复行的出现次数，排名题检查顺序，空结果也检查列数。金额按整数分比较，比率可以指定容差。

**区分查询错误和评测故障。** [评分器](src/datapilot/reward.py)记录每份快照的得分与原因，最终取最低分。如果标准结果损坏或数据库不可用，评测中断，避免把环境故障记为模型答错。

### 执行边界

[执行器](src/datapilot/executor.py)通过 SQLGlot 检查单条查询，限制可访问的表、列和函数。生成的 SQL 在独立进程中只读访问文件快照，并受超时、行数和字节数限制。内存库只运行预先登记的固定查询。

项目目前使用本地合成数据。有限快照只能检验已覆盖的场景。接入真实业务库前，还需配置最小权限、操作系统级资源隔离和业务复核。

## 数据与基线

题库使用订单、订单明细、商品和退款四张表。退款只能追溯到订单，因此题库不要求把退款分摊到商品品类。各集合按模板和种子分开，共有 **142 个模板族、1,620 道 SQL 题、10 道澄清题、3,560 个快照实例**。

| 集合                                    |        规模 | 用途                                                               |
| --------------------------------------- | ----------: | ------------------------------------------------------------------ |
| [训练集](data/manifests/train.jsonl)     |    1,200 道 | 100 个模板族（原有 40 族 480 道含 160 道 GRPO 采样题 + 新增 60 族 720 道） |
| [开发集](data/manifests/dev.jsonl)       | 100 + 10 道 | 10 个模板族用于评测，10 道澄清题单独保留                           |
| [独立测试集](data/manifests/test.jsonl)  |      120 道 | 评估训练未见的 12 个模板族                                         |
| [挑战集](data/manifests/challenge.jsonl) |      200 道 | 20 个关联与聚合陷阱模板族，每族 10 道，单独报告                    |

Base 和 SFT 使用同一套 `d2-v2` 开发集；训练集已扩充至 `d2-v2-train1200`（1,200 条）。100 道开发集 SQL 题各用贪心解码生成一次，10 道澄清题单独保留。只有在单笔退款和拆分退款两份快照上都答对，才计为答对一题。评测最后一行显示 EX、答对题数、总题数和百分比，百分比保留两位小数。

## 训练与评测命令

以下命令使用 Windows CMD，从仓库根目录运行。已有 Full 权重时，可直接跳到[评测 SFT](#评测-sft)，无需重新训练。

```cmd
conda activate datapilot-rl
set PYTHONPATH=%CD%\src
```

按[实验配置](configs/study.yaml)将指定版本的 Qwen 权重、配置和分词器放入 `artifacts/base/`。生成 SQL 需要 CUDA，LoRA 训练需要单张支持 BF16 的显卡。

首次配置时，先安装与 CUDA 匹配的 PyTorch 2.9.0，再安装 [pyproject.toml](pyproject.toml) 的 `sft` 可选依赖。已有可用训练环境可跳过此步。

```cmd
python -m pip install -e ".[sft]"
```

### 评测 Base

先生成预测，再用 CPU 并行评分。首次运行和中断后续跑都可以使用第一条命令。

```cmd
python -X utf8 -m datapilot.model --resume
python -X utf8 -m datapilot.evaluate --workers 3
```

预测保存在 `artifacts/base-outputs-d2-v2.jsonl`。如果已经完成评分，用以下命令重新执行并核对已有结果，无需再次推理。

```cmd
python -X utf8 -m datapilot.evaluate --replay --workers 3
```

### 检查 SFT 数据和配置

第一条命令检查训练标签、样本长度和重复样本。第二条核对基座权重、LoRA 目标层和分词边界。两条命令都不会启动训练。

```cmd
python -X utf8 -m datapilot.sft.sft_data
python -X utf8 -m datapilot.sft.train_sft
```

### 设置训练轮数

在 [configs/sft.yaml](configs/sft.yaml) 中修改对应字段，轮数须为正整数。以下示例将全量训练和试训都设为 4 轮。

```yaml
epochs: 4        # Full 全量训练
smoke_epochs: 4  # Smoke 小样本试训
```

按单卡、微批大小 1、梯度累积 8 次计算，1,200 条数据每轮更新 150 次参数，4 轮共更新 600 次。训练结束时只保存最终适配器，不保存每轮的检查点。

### 运行 SFT 试训和全量训练

先用 16 条样本试训，检查 `artifacts/sft-smoke-v2/training.json` 中的损失和梯度范数。

```cmd
python -X utf8 -m datapilot.sft.train_sft --train smoke
```

确认试训正常后，用全部 1,200 条样本训练。两种模式都从原始基座开始，Full 不会接着 Smoke 的权重训练。

```cmd
python -X utf8 -m datapilot.sft.train_sft --train full
```

[训练脚本](src/datapilot/sft/train_sft.py)使用 TRL 和 PEFT，在 `q_proj`、`v_proj` 上训练 LoRA。输出目录包含适配器、分词器和 `training.json`，可查看实际轮数、更新步数、损失、耗时和峰值显存。

**更换轮数重新训练前**，请先按实验版本归档原有输出。当前版本 Smoke 使用 `artifacts/sft-smoke-v2/`，Full 使用 `artifacts/sft-v2/`，原有的 `artifacts/sft-v1/` 基线输出会被完整保留。目录已存在时训练会停止。更换 Full 权重时，也要归档对应的开发集预测和评分文件，避免与新一轮评测冲突。

### 评测 SFT

首次运行时，脚本默认加载 `artifacts/base/` 和 `artifacts/sft-v2/`，生成 100 条预测并自动评分。

```cmd
python -X utf8 -m datapilot.sft.eval_sft
```

中断后继续，或对同一份完整预测重新评分，使用以下命令。如需复测原有 `sft-v1` 基线，可通过 `--adapter` 指定对应目录。

```cmd
python -X utf8 -m datapilot.sft.eval_sft --resume
python -X utf8 -m datapilot.sft.eval_sft --adapter artifacts/sft-v1 --resume
```

续跑会核对适配器权重和配置摘要。预测保存在 `artifacts/<adapter>-dev-d2-v2.jsonl`（默认 `artifacts/sft-v2-dev-d2-v2.jsonl`）。更换权重后需重新生成预测。`--resume` 仅用于继续评测，不能恢复训练。

### GRPO 奖励预检

使用 Base 从 20 个训练模板族各抽一题，每题采样 4 条 SQL，再检查同组候选能否得到不同奖励。这一步只采样和评分，不更新模型参数。

```cmd
python -X utf8 -m datapilot.grpo.preflight
python -X utf8 -m datapilot.grpo.reward_audit --workers 3
```

已完成预检时，可以直接复核已有候选的评分。

```cmd
python -X utf8 -m datapilot.grpo.reward_audit --replay --workers 3
```

## 开发路线

| 阶段          | 状态   | 目标                                                       |
| ------------- | ------ | ---------------------------------------------------------- |
| 多快照评测    | 已完成 | 用固定查询验证重复关联、连接丢行、月份边界和等额误去重     |
| 数据与基线    | 已完成 | 冻结数据划分，记录原始模型的逐题表现                       |
| 监督微调      | 已实现 | 使用 LoRA 微调 Qwen，重载权重后复测开发集                  |
| GRPO 对照实验 | 计划中 | 从同一份 SFT 权重出发，比较单快照和多快照奖励对模型的影响  |
| 服务与应用    | 计划中 | 提供 SQL 生成服务，接入 DataPilot-Agent 并完成真实会话验证 |

[实验配置](configs/study.yaml)预先约定了对照组、生成预算和检查点选择规则。后续实验将同时观察两件事：多快照能过滤多少碰巧答对的 SQL，以及更严格的判分会让多少组训练候选全部得零分。
