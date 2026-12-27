<div align="center">

# DataPilot-RL

**面向电商数据分析的 Text-to-SQL 多快照评测与强化学习研究框架**

*Multi-Snapshot Verification & Reinforcement Learning for E-Commerce Text-to-SQL*

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![SQLite](https://img.shields.io/badge/SQLite-Read--Only-003B57?logo=sqlite&logoColor=white)](src/datapilot/executor.py)
[![Base Model](https://img.shields.io/badge/Base-Qwen2.5--Coder--1.5B-6554C0)](src/datapilot/model.py)
[![Training](https://img.shields.io/badge/RL-LoRA%20SFT%20%2B%20GRPO-00A67E)](src/datapilot/grpo/train_grpo.py)

</div>

---

## 目录

- [项目简介](#项目简介)
- [核心功能](#核心功能)
- [系统架构与工作原理](#系统架构与工作原理)
- [数据集与评测基准](#数据集与评测基准)
- [项目文件树结构](#项目文件树结构)
- [环境要求与配置](#环境要求与配置)
- [快速开始](#快速开始)
- [训练与实验复现](#训练与实验复现)
- [实验结果与分析](#实验结果与分析)
- [运行测试与参与贡献](#运行测试与参与贡献)

---

## 项目简介

在电商数据分析（Text-to-SQL）任务中，直接基于单份数据库执行结果进行评测或强化学习训练，往往面临四大核心痛点：

1. **单快照漏检静默口径错误**：例如一笔退款拆分为多笔到账时，直接关联订单表与退款表会重复累加实付金额；若只在单笔退款数据上测试，错误 SQL 也能偶然输出正确数值，从而混过奖励判分。
2. **字符串匹配失真与口径模糊**：语义等价的 SQL 写法多种多样，必须基于业务结果（整数分金额、无序多重集、有序排名、空结果列数与比率容差）而非 SQL 文本相似度判分。
3. **GRPO 组内奖励退化**：在已拟合的 SFT 训练集内采样容易出现全对/全错组（组内方差为 0，无有效相对优势梯度），需要独立的未见题库、配对反例设计与动态采样机制。
4. **执行安全与实验可复现性风险**：模型生成的 SQL 可能包含越权表列、危险函数或慢查询；若不严格隔离模型输入与标准答案、不冻结数据与提示版本摘要，不同实验极易混用或失真。

**DataPilot-RL** 构建了一套完整的电商 Text-to-SQL **多快照可验证奖励评测与强化学习研究闭环**。框架在多份结构相同、数据分布不同的只读 SQLite 快照上执行同一条 SQL，仅当全部快照均通过业务结果校验时才赋予正奖励；在此基础上完整实现了 LoRA 监督微调（SFT）、GRPO 奖励预检与多组消融训练、三快照正式评测（含模板族 Cluster Bootstrap）以及本地 OpenAI 兼容推理服务（可与配套的 `DataPilot-Agent` 直接联调）。

---

## 核心功能

- **多快照对抗性可验证奖励**：为每道题按固定种子重建多份同构异数 SQLite 快照（如单笔退款 `simple`、拆分退款 `split` 与留出边界 `held`），逐份判分并取最低分，精准暴露一对多关联放大、聚合粒度错误、月末边界与同额误去重等业务陷阱。
- **受限只读进程隔离执行器**：通过 [`executor.py`](src/datapilot/executor.py) 集成 `SQLGlot` 语法与表/列/函数白名单检查，在独立子进程中以只读模式执行单条 SQL，并受超时、行数与字节数约束；严格区分 SQL 错误与评测环境故障。
- **冻结基准与零泄漏数据流水线**：覆盖订单、订单明细、商品与退款四张表（金额统一采用整数分），按模板族划分 `train / grpo500-v1 / grpo-refund-v2 / dev / test / challenge`，由独立 Python 参考逻辑核验标准答案，并通过 [`benchmark.py`](src/datapilot/benchmark.py) 校验清单、提示与解码参数摘要。
- **LoRA SFT 与 GRPO 消融训练体系**：支持 `Qwen2.5-Coder-1.5B-Instruct` 单卡 LoRA SFT、独立题库与退款配对题库奖励预检、温度敏感性对照，以及 K=8 五臂单因素对照实验（`scale`、`dynamic` 动态采样、`staged` 分阶段离散奖励与 `single` 单快照基线）。
- **三快照正式评测与 Bootstrap 统计**：[`eval_release.py`](src/datapilot/eval_release.py) 按 [`configs/eval.yaml`](configs/eval.yaml) 在独立测试集与挑战集上执行三快照评测，输出配对差异与 2000 次模板族 Cluster Bootstrap 95% 置信区间（支持 `--resume` 断点续跑与 `--analyze` 纯 CPU 重算）。
- **本地 FastAPI 推理服务与 Parity 校验**：[`serve.py`](src/datapilot/serve.py) 在 `127.0.0.1` 提供 OpenAI 兼容 `/v1/chat/completions`、`/v1/models` 与 `/health` 接口，支持 `--adapter` 切换权重、导出版本清单（`--write-manifest`）及离线生成一致性（`--parity`）核对。

---

## 系统架构与工作原理

### 1. 多快照评测与奖励闭环

```mermaid
flowchart LR
    A["问题、表结构与业务口径"] --> B["本地模型 / LoRA 生成 SQL"]
    B --> C["SQLGlot 预检 + 只读子进程执行器"]
    D["按固定种子重建的多份 SQLite 快照"] --> C
    C --> E["业务结果比较器（整数分 / 多重集 / 顺序）"]
    F["离线 Python 核验标准结果"] --> E
    E --> G["逐题得分与错误归因"]
    E --> H["多快照最低分奖励（SFT 评测 / GRPO 更新）"]
```

- **输入与答案分离**：[`prompts.py`](src/datapilot/prompts.py) 只向模型提供问题、SQLite 方言、授权表结构、字段关联关系与业务规则；标准 SQL 与快照摘要严格保留在离线评测侧。
- **按业务结果判分**：[`compare.py`](src/datapilot/compare.py) 允许不同等价 SQL 写法；无序题保留重复行频次，排名题校验行序，空结果核对列数，金额按整数分精确比较，比率支持指定容差。
- **区分查询错误与评测故障**：[`reward.py`](src/datapilot/reward.py) 记录每份快照得分与失败原因并取最小值；若标准结果损坏或数据库不可用则立即中断评测，避免将环境故障误记为模型零分。
- **执行边界说明**：项目当前使用本地合成数据，有限快照仅覆盖已构造场景；接入真实生产库前还需配置最小权限、操作系统级资源隔离与业务复核。

### 2. 多快照反例演示

> 示例问题：**2025 年 3 月下单的订单，扣除全部成功退款后，净销售额是多少？**

3 月有两笔订单，实付分别为 10,000 分和 5,000 分；第一笔订单分两次退款（1,000 分 + 500 分），正确净销售额为 **13,500 分**。若直接 `JOIN` 订单表与退款表，第一笔订单会展开为两行导致 10,000 分被重复累加；只有先按 `order_id` 汇总退款再关联订单表才能得到正确结果：

| 同一道题的三份快照 | 正确净额（分） | 查询 A · 直接关联 | 查询 B · 先汇总退款 |
| :--- | :---: | :---: | :---: |
| 订单 1 退款两笔 | 13,500 | 23,500 | 13,500 |
| 订单 1 只退款一笔 | 14,000 | 14,000 | 14,000 |
| 订单 1 退款两笔，订单 2 退款一笔 | 12,700 | 22,700 | 12,700 |
| **最终奖励（全通过计 1）** | - | **0** | **1** |

仅凭第二份快照，两条 SQL 都能得满分；加入拆分退款快照后，查询 A 的重复计数缺陷立即暴露。

<details>
<summary><b>点击展开：查看查询 B 完整 SQL 与演示源码入口</b></summary>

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

> `LEFT JOIN` 保留无退款订单，`COALESCE` 将缺失退款视为 0；日期按下单日采用半开区间筛选，排除 4 月 1 日订单。

相关源码：[两条查询与原始数据](data/fixtures/sales.py) · [逐快照评分入口](data/fixtures/verify.py) · [更多业务反例](data/fixtures/pairs.py)

</details>

---

## 数据集与评测基准

题库覆盖 `orders`、`order_items`、`products`、`refunds` 四张表，金额均以整数分表示，退款按订单维度关联。所有清单均按模板族切分并由 [`dataset.py`](src/datapilot/dataset.py) 按固定种子重建快照（主基准包含 192 个模板族、2,120 道 SQL 题和 10 道澄清题，另建 200 道退款配对训练题）：

| 数据清单 | SQL 题数 | 模板族 | 用途与切分隔离说明 |
| :--- | :---: | :---: | :--- |
| [`train.jsonl`](data/manifests/train.jsonl) | 1,200 | 100 | LoRA 监督微调训练集（含原 160 题预检标记） |
| [`grpo500-v1.jsonl`](data/manifests/grpo500-v1.jsonl) | 500 | 50 | 与 SFT 隔离的独立 GRPO 奖励预检与训练题库（10 订单筛选 × 5 统计需求） |
| [`grpo-refund-v2.jsonl`](data/manifests/grpo-refund-v2.jsonl) | 200 | 20 | 单笔/累计退款配对 GRPO 题库，专门构造 `simple` 与 `split` 奖励分歧 |
| [`dev.jsonl`](data/manifests/dev.jsonl) | 100 | 10 | 调优与轮次选择开发集（另单独保留 10 道澄清题） |
| [`test.jsonl`](data/manifests/test.jsonl) | 120 | 12 | 评估未见模板泛化能力的独立测试集 |
| [`challenge.jsonl`](data/manifests/challenge.jsonl) | 200 | 20 | 聚焦多表关联、去重、边界与复杂聚合的困难挑战集 |

---

## 项目文件树结构

```text
DataPilot-RL/
├── README.md                           # 项目说明文档（当前文件）
├── pyproject.toml                      # Python 依赖及可选分组（serve / sft）
├── configs/                            # 冻结训练与评测配置文件
│   ├── sft.yaml                        # LoRA SFT 超参数、基座修订版本与小样本冒烟配置
│   ├── grpo.yaml                       # GRPO 学习率、β、适配器摘要与 K=8 study_v2 参数
│   ├── study.yaml                      # 实验版本、随机种子、预算与评估指标定义
│   └── eval.yaml                       # eval-v1 独立测试集/挑战集正式评测与 Bootstrap 清单
├── data/
│   ├── fixtures/                       # 退款案例、业务反例与固定快照登记（verify.py 等）
│   └── manifests/                      # 冻结的题目清单、模板族、种子与结果摘要（6 份 JSONL）
├── src/datapilot/                      # 核心源码包
│   ├── dataset.py                      # 题目生成与按种子重建多份 SQLite 快照
│   ├── prompts.py                      # 组织问题、表结构与业务口径提示词
│   ├── executor.py                     # SQLGlot 预检与子进程只读受限执行器
│   ├── compare.py                      # 业务结果比较器（多重集 / 顺序 / 整数分 / 容差）
│   ├── reward.py                       # 多快照奖励聚合与故障归因
│   ├── benchmark.py                    # 清单摘要、模型版本、提示与解码配置防混用校验
│   ├── model.py                        # 加载本地 Qwen 基座与 LoRA 适配器生成 SQL
│   ├── serve.py                        # FastAPI 本地 OpenAI 兼容推理服务与 Parity 校验
│   ├── evaluate.py                     # 开发集预测回放与首次执行准确率计算
│   ├── eval_release.py                 # 独立测试集与挑战集三快照正式评测与 Cluster Bootstrap
│   ├── sft/                            # 监督微调模块
│   │   ├── sft_data.py                 # 训练集分词、监督标签构造与重复样本检查
│   │   ├── train_sft.py                # LoRA SFT 训练与逐轮权重保存
│   │   ├── eval_sft.py                 # 重载适配器生成并评测开发集 SQL
│   │   └── eval_epochs.py              # 多轮次开发集 EX 对比与最佳轮次选择
│   └── grpo/                           # 强化学习预检、训练与消融模块
│       ├── pool.py                     # 生成与校验 500 道独立 GRPO 题库
│       ├── paired.py                   # 生成与控制变量校验 200 道退款配对题库
│       ├── preflight.py                # 按模板族/训练顺序抽样并生成多候选 SQL
│       ├── reward_audit.py             # 单/双快照奖励审计与混合组统计（支持 --replay）
│       ├── train_grpo.py               # 单卡 GRPO / DAPO 动态采样 / 分阶段奖励训练入口
│       ├── eval_study.py               # K=8 五项消融实验开发集复测
│       └── compare.py                  # 不同模型开发集错题与奖励分布对比
├── tests/                              # 单元测试、回归测试与数据核对
├── artifacts/                          # 本地基座模型、LoRA 适配器与原始生成记录（Git 忽略）
└── reports/                            # 本地评测报告、奖励审计与 Bootstrap 汇总（Git 忽略）
```

---

## 环境要求与配置

### 1. 硬件与软件要求

| 配置项 | CPU 离线演示与回归测试 | 单卡 GPU 训练、评测与本地推理服务 |
| :--- | :--- | :--- |
| **Python 环境** | Python 3.11+（推荐 Conda 环境 `datapilot-rl`） | Python 3.11+（Conda 环境 `datapilot-rl`） |
| **硬件依赖** | 仅 CPU，无需 GPU 或模型权重 | 单张 NVIDIA GPU（如 RTX 5060 Ti 等支持 CUDA 的显卡，D4 4 候选训练峰值显存约 3.3 GiB） |
| **核心依赖** | `sqlglot`（仅基础安装） | GPU 版 PyTorch + `transformers`、`peft`、`trl`、`accelerate`、`fastapi`、`uvicorn` |
| **本地产物** | 无需额外下载 | 本地基座 `artifacts/base`（`Qwen2.5-Coder-1.5B-Instruct`）及对应 LoRA 适配器 |

### 2. 安装依赖

```bash
# 1. 克隆仓库并进入目录
git clone https://github.com/0xbliss300/DataPilot-RL.git
cd DataPilot-RL

# 2. 创建并激活 Conda 环境
conda create -n datapilot-rl python=3.11 -y
conda activate datapilot-rl

# 3. 安装基础包（支持全部 CPU 离线反例演示与回归测试）
python -m pip install -e .

# 4. 如需启动本地推理服务，安装 serve 依赖
python -m pip install -e ".[serve]"

# 5. 如需运行微调 / GRPO 训练与 GPU 评测（请先按本机 CUDA 安装 GPU 版 PyTorch）
python -m pip install -e ".[sft]"
```

> 提示：仓库不包含大模型权重、本地检查点及实验报告（`artifacts/` 与 `reports/` 均由 `.gitignore` 忽略）。

<details>
<summary><b>点击展开：核心 YAML 配置文件说明</b></summary>

- [`configs/sft.yaml`](configs/sft.yaml)：固定基座 `Qwen/Qwen2.5-Coder-1.5B-Instruct`、数据版本 `d2-v2-train1200`、提示版本 `d2-v1`、LoRA（`rank=8`、`alpha=16`、`q_proj/v_proj`）、`lr=1e-4`、4 epochs 及 16 条小样本冒烟参数。
- [`configs/grpo.yaml`](configs/grpo.yaml)：绑定 `sft-v3-e2` 适配器 SHA-256 摘要，设置 `lr=5e-6`、`max_completion_length=256`、`beta=0.0`（不额外引入参考模型 KL 惩罚），以及 `study_v2` 的 K=8、温度 `1.2`、20/200 步与动态采样上限 200 组参数。
- [`configs/study.yaml`](configs/study.yaml)：统一管理随机种子（`42`）、数据切分规模、默认 GRPO 候选数与更新预算以及配对差异 Bootstrap 指标口径。
- [`configs/eval.yaml`](configs/eval.yaml)：配置 `eval-v1` 在 `test`（120 题）与 `challenge`（200 题）上对 `B (sft-v3-e2)`、`G (d4-k8-single)` 与 `C (d4-k8-scale)` 的三快照正式评测及 2000 次模板族 Bootstrap。

</details>

---

## 快速开始

### 第一步：CPU 离线运行多快照反例演示

无需模型权重、GPU 或 API 密钥，在仓库根目录直接验证多快照评分逻辑：

```bash
python -X utf8 -m data.fixtures.verify
```

输出的 JSON 中，查询 A 的 `scores.A.scores` 为 `[0, 1, 0]`，查询 B 的 `scores.B.scores` 为 `[1, 1, 1]`；同时输出连接丢行、月份边界与等额订单误去重等业务反例验证结果。

### 第二步：启动本地推理服务（可对接 DataPilot-Agent）

在具备 CUDA、Transformers、PEFT 与 `.[serve]` 依赖的 `datapilot-rl` 环境中，准备好 `artifacts/base` 与目标 LoRA 适配器（默认 `artifacts/sft-v3/sft-v3-e2`，传 `--adapter base` 可加载裸基座）：

```bash
# 启动默认 V3-e2 推理服务（监听 127.0.0.1:8000，单进程串行推理）
python -X utf8 -m datapilot.serve --port 8000

# 或切换其他适配器 / 导出版本清单 / 与离线开发集预测做 Parity 一致性校验
python -X utf8 -m datapilot.serve --adapter artifacts/d4-k8-scale --port 8000
python -X utf8 -m datapilot.serve --adapter artifacts/d4-k8-scale --write-manifest artifacts/d4-k8-scale/manifest.json
python -X utf8 -m datapilot.serve --adapter artifacts/sft-v3/sft-v3-e2 --parity artifacts/d4-study-sft-dev.jsonl
```

在另一终端检查服务加载状态（前台运行时按 `Ctrl+C` 释放显存，请勿同时启动多个副本）：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

- **`GET /v1/models`**：返回当前加载模型名（默认 `sft-v3-e2`）。
- **`POST /v1/chat/completions`**：接受 `model`、`messages`、`temperature=0`、`stream=false` 与 `max_tokens`（1~256），输入上限 2048 tokens；仅应用聊天模板并返回生成文本，不直接执行业务库查询。

### 第三步：运行 `eval-v1` 三快照正式评测

按 [`configs/eval.yaml`](configs/eval.yaml) 对独立测试集（120 题）与挑战集（200 题）执行三快照正式评测与 2000 次模板族 Bootstrap 统计（支持 `--resume` 断点续跑及 `--analyze` 纯 CPU 重算报告）：

```bash
# 完整执行推理、三快照判分与统计分析
python -X utf8 -m datapilot.eval_release --run --analyze

# 已有原始生成文件时，仅在 CPU 上重新计算统计与 Bootstrap 报告
python -X utf8 -m datapilot.eval_release --analyze
```

---

## 训练与实验复现

### 1. GRPO 题库构造与奖励预检（独立题库 & 退款配对题库）

在正式启动 RL 训练前，使用固定权重预检不同采样策略下的混合组比例（组内既有答对也有答错的样本才具备有效相对优势）：

```bash
# (A) 500 道独立 GRPO 题库预检（复核已有报告时对最后一条加 --replay）
python -X utf8 -m datapilot.grpo.pool
python -X utf8 -m datapilot.grpo.preflight --independent --adapter artifacts/sft-v3/sft-v3-e2
python -X utf8 -m datapilot.grpo.reward_audit --independent --adapter artifacts/sft-v3/sft-v3-e2 --workers 3

# (B) 200 道退款配对题库预检（可加 --train-order 按训练打乱前 20 题，或 --fresh 抽新题，并对照温度 0.8/1.0/1.1/1.2）
python -X utf8 -m datapilot.grpo.paired
python -X utf8 -m datapilot.grpo.preflight --paired --train-order --temperature 1.2 --adapter artifacts/sft-v3/sft-v3-e2
python -X utf8 -m datapilot.grpo.reward_audit --paired --train-order --temperature 1.2 --adapter artifacts/sft-v3/sft-v3-e2 --workers 3
```

> 审计指标说明：`multi.mixed` 统计双快照组内有对有错的题数，`executable_mixed` 统计排除截断与执行失败后仍有对有错的组，`changed_groups` 统计单/双快照奖励向量存在实质差异的题数。

### 2. D4 单卡 GRPO 双分支训练（`single` vs `multi`）

[`train_grpo.py`](src/datapilot/grpo/train_grpo.py) 自动校验基座、适配器与题库 SHA-256 摘要，仅更新已有 LoRA 权重；`single` 仅用 `simple` 快照计奖，`multi` 要求双快照全通过（`beta=0.0`，每步 1 题、4 条候选分 4 次梯度累积）：

```bash
# 冒烟验证与短训对照（省略 --steps 默认跑满 20 步，输出至 artifacts/grpo-single-v1 与 artifacts/grpo-v1）
python -X utf8 -m datapilot.grpo.train_grpo --branch multi --steps 1
python -X utf8 -m datapilot.grpo.train_grpo --branch single --steps 5
python -X utf8 -m datapilot.grpo.train_grpo --branch multi --steps 5

# 复测开发集（单快照分支替换 --adapter 路径即可）
python -X utf8 -m datapilot.sft.eval_sft --adapter artifacts/grpo-v1
```

> 常用开关：追加 `--paired` 切换至 `grpo-refund-v2`（输出至独立目录不覆盖旧模型）；追加 `--temperature` 覆盖默认采样温度；目标目录已存在时可用 `--attempt 2` 从原始 SFT 重新训练；每次运行可核对产物目录下的 `run.json`、`rollouts.jsonl` 与 `training.json`。

### 3. K=8 五项单因素消融实验（`study_v2`）

统一基于 `sft-v3-e2`、`grpo-refund-v2`、种子 `42`、温度 `1.2`、学习率 `5e-6` 与 `K=8` 候选数运行五项对照（保留已有产物时切勿重复覆写训练）：

```bash
# 1. K=8 预检与奖励审计
python -X utf8 -m datapilot.grpo.preflight --paired --train-order --temperature 1.2 --k 8 --adapter artifacts/sft-v3/sft-v3-e2
python -X utf8 -m datapilot.grpo.reward_audit --paired --train-order --temperature 1.2 --k 8 --adapter artifacts/sft-v3/sft-v3-e2 --workers 4

# 2. 四组训练分支（scale 第 20 步作为所有短训分支的共同双快照对照）
python -X utf8 -m datapilot.grpo.train_grpo --study-arm scale
python -X utf8 -m datapilot.grpo.train_grpo --study-arm dynamic
python -X utf8 -m datapilot.grpo.train_grpo --study-arm staged
python -X utf8 -m datapilot.grpo.train_grpo --study-arm single

# 3. 统一在开发集贪心复测（双快照判分）
python -X utf8 -m datapilot.grpo.eval_study
```

<details>
<summary><b>点击展开：K=8 五项消融分支设计细节</b></summary>

1. **K=4 vs K=8 采样多样性对照**：在相同题序下将每题候选数翻倍至 8，对比组内多样性与总生成量。
2. **`scale`（多快照二值奖励长训）**：按固定题序执行 200 步（每 20 步保存检查点），第 20 步同时作为全部短训分支的共同基线对照。
3. **`dynamic`（DAPO 风格动态采样）**：按题序跳过双快照奖励全同组，收满 20 个有效混合组即停止（最多采样 200 组），保留 GRPO 损失并在 `rollouts.jsonl` 中通过 `accepted` 标记入训组。
4. **`staged`（分阶段离散奖励，20 步）**：拒绝/超时/截断等未识别失败计 `0`，未知列或歧义列计 `0.05`，执行成功但列数或类型不符计 `0.1`，行数或值错误计 `0.2`，仅 `simple` 正确计 `0.4`，双快照全正确计 `1.0`（执行失败优先）。
5. **`single`（单快照二值奖励，20 步）**：仅依据 `simple` 快照给二值奖励，与双快照分支对照。

</details>

---

## 实验结果与分析

### 1. 开发集 LoRA SFT 轮次对照（100 道 SQL 题）

每题贪心解码生成 1 条 SQL，要求同时通过 `simple`（单笔退款）与 `split`（拆分退款）两份快照才计正确；**`Qwen2.5-Coder-1.5B-Instruct` 的双快照执行准确率（EX）从 13% 提升至 90%**：

| 模型 | 训练样本 | 训练轮次 | 开发集双快照 EX |
| :--- | :---: | :---: | :---: |
| 原始基座（`Qwen2.5-Coder-1.5B-Instruct`） | 0 | — | 13/100 (13%) |
| LoRA SFT | 480 | 4 | 83/100 (83%) |
| LoRA SFT | 1,200 | 1 | 80/100 (80%) |
| **LoRA SFT（`sft-v3-e2`）** | **1,200** | **2** | **90/100 (90%)** |
| LoRA SFT | 1,200 | 3 | 80/100 (80%) |
| LoRA SFT | 1,200 | 4 | 80/100 (80%) |

- **轮次敏感性**：1,200 样本第 2 轮补齐了第 1 轮漏掉的全部 10 道分类销量题，但第 3 轮起 10 道日期去重题出现过拟合退化；第 2 轮剩余的 10 道错题全部涉及“按订单汇总退款”。
- **多快照检错价值**：第 4 轮模型在单笔退款快照上答对 88/100，加入拆分退款快照后仅 80/100 通过（例如筛选“累计退款低于 440 分”时，逐笔过滤误将拆分为 300+200=500 分的订单计入）。

### 2. GRPO 奖励预检分析（训练集内 vs 独立题库）

按每题 4 条候选、抽取 20 个模板族测量组内奖励差异：在已训练的 SFT 训练集内，第 2/4 轮 SFT 模型的双快照混合组均跌至 `0/20`（无梯度信号）；切换至未见的 [`grpo500-v1.jsonl`](data/manifests/grpo500-v1.jsonl)（`sft-v3-e2`，种子 42，温度 0.8）后，组内奖励信号恢复：

| 独立题库评分方式（`grpo500-v1`） | 全错组 | 混合组（有效梯度） | 全对组 | 正奖励候选 |
| :--- | :---: | :---: | :---: | :---: |
| 单快照（`simple`） | 12 | 6/20 (30%) | 2 | 20/80 |
| 双快照（`simple` + `split`） | 15 | 5/20 (25%) | 0 | 11/80 |

### 3. 独立测试集与挑战集正式评测（`eval-v1`）

基于数据版本 `d2-v2`、提示 `d2-v1`、贪心解码（`max_new_tokens=256`），采用**三快照严格判分**（`simple` + `split` + `held` 全通过计 1 分）并执行 2000 次模板族 Cluster Bootstrap：

| 切分 | 组别 | 模型 | 三快照 EX | 仅 `simple` | 仅 `split` | 仅 `held` | 截断 | 平均耗时 (ms) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `test` (120 题) | B | `sft-v3-e2` | **71/120 (59.17%)** | 72 | 71 | 71 | 0 | 224.01 |
| `test` (120 题) | G | `d4-k8-single` | **67/120 (55.83%)** | 68 | 67 | 67 | 0 | 175.62 |
| `test` (120 题) | C | `d4-k8-scale` | **69/120 (57.50%)** | 70 | 69 | 69 | 0 | 220.57 |
| `challenge` (200 题) | B | `sft-v3-e2` | **43/200 (21.50%)** | 43 | 54 | 54 | 0 | 302.30 |
| `challenge` (200 题) | G | `d4-k8-single` | **42/200 (21.00%)** | 42 | 53 | 53 | 0 | 290.65 |
| `challenge` (200 题) | C | `d4-k8-scale` | **52/200 (26.00%)** | 52 | 63 | 63 | 0 | 287.47 |

<details>
<summary><b>点击展开：配对差异、2000 次模板族 Bootstrap 95% 置信区间与主要错误洞察</b></summary>

| 切分 | 对照组 | 点估计（百分点） | 95% CI（百分点） | 前者独对 | 后者独对 | 文本变化题数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `test` | C (`d4-k8-scale`) − B (`sft-v3-e2`) | -1.67 pp | `[-10.00, +5.00]` pp | 2 | 4 | 28 |
| `test` | C (`d4-k8-scale`) − G (`d4-k8-single`) | +1.67 pp | `[-1.67, +7.50]` pp | 3 | 1 | 26 |
| `test` | G (`d4-k8-single`) − B (`sft-v3-e2`) | -3.33 pp | `[-9.17, +0.00]` pp | 0 | 4 | 5 |
| `challenge` | C (`d4-k8-scale`) − B (`sft-v3-e2`) | **+4.50 pp** | `[-2.50, +14.50]` pp | 13 | 4 | 79 |
| `challenge` | C (`d4-k8-scale`) − G (`d4-k8-single`) | **+5.00 pp** | `[-1.00, +14.50]` pp | 12 | 2 | 69 |
| `challenge` | G (`d4-k8-single`) − B (`sft-v3-e2`) | -0.50 pp | `[-3.00, +1.50]` pp | 1 | 2 | 27 |

- **关键观察**：在 `challenge` 困难挑战集上，多快照长训模型 `d4-k8-scale` 相比 SFT 基线与单快照 GRPO 分别取得 **+4.50 pp** 与 **+5.00 pp** 点估计提升（例如 `multi_paid` 模板由 `1/10` 跃升至 `10/10`），但在 20 个模板族上的 95% 置信区间仍跨越 0，提示需进一步扩大未见模板多样性。
- **主要瓶颈**：在未见模板（`test` 与 `challenge`）中，半数以上错题的首要失败原因为 `unknown_column`（字段名幻觉，如误用 `orders.order_id` 或 `refunds.day`），其次为业务口径偏差（`value_or_order`）与行数错误（`row_count`）。

</details>

---

## 运行测试与参与贡献

### 1. 运行离线回归测试

所有自动化单元测试与回归测试均可在 CPU 上独立运行，无需模型权重或 GPU：

```bash
python -X utf8 -m unittest discover -s tests -v
```

### 2. 参与贡献

欢迎通过 Issue 反馈问题、讨论多快照奖励设计或提交 Pull Request：

1. Fork 本仓库并创建特性分支（`git checkout -b feat/your-feature`）。
2. 修改核心逻辑或数据模板时，保持 CPU 离线评测与只读执行边界，补充最小复现/回归测试用例，确保不将模型权重、临时数据库或敏感数据提交至仓库。
3. 在本地 `datapilot-rl` 环境中运行全量回归测试并确保通过（`python -X utf8 -m unittest discover -s tests -v`）。
4. 提交清晰的 Commit 信息并推送分支，随后发起 Pull Request。
