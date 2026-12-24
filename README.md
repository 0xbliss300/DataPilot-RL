<h1 align="center">DataPilot-RL</h1>

## 本地 V3-e2 推理

在已具备 CUDA、Transformers 和 PEFT 的 datapilot-rl 环境中，从仓库根目录执行以下命令。保留现有 GPU 版 PyTorch，准备好 artifacts/base 和 artifacts/sft-v3/sft-v3-e2。

```powershell
python -m pip install -e ".[serve]"
python -X utf8 -m datapilot.serve --port 8000
```

服务仅监听 127.0.0.1，单进程串行推理。在另一终端执行 `Invoke-RestMethod http://127.0.0.1:8000/health` 检查加载状态。前台运行时按 Ctrl+C 释放显存。不要同时启动多个副本。

GET /v1/models 返回 sft-v3-e2。POST /v1/chat/completions 接受 model、messages、temperature=0、stream=false 和 max_tokens（1 到 256），输入最多 2048 tokens。客户端提供提示，服务应用聊天模板。该端点只生成文本，业务库查询由 DataPilot-Agent 受限执行。独立的 /v1/sql/generate 契约保持原样。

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

原预检从 SFT 训练集内抽样。第 2 轮模型在这批题上也得到 80/80，双快照混合组为 0/20。为检查未见问题上的奖励差异，另建了 [500 道独立 GRPO 训练题](data/manifests/grpo500-v1.jsonl)。10 种订单筛选条件与 5 种统计需求组合成 50 个模板族，每族 10 题。生成时检查题目、SQL 骨架、种子及快照与原题库的重叠，并用 Python 独立核对标准查询结果。

**独立题库预检**使用同一第 2 轮模型、种子 42、温度 0.8，从 50 个模板族固定抽取 20 个，每族一道题，每题 4 条候选。以下比例只描述本次抽样。

| 评分方式 | 全错组 | 混合组 | 全对组 | 正奖励候选 |
|---|---:|---:|---:|---:|
| 单快照 | 12 | 6/20（30%） | 2 | 20/80 |
| 双快照 | 15 | 5/20（25%） | 0 | 11/80 |

使用已有适配器运行独立预检时，采样与评分均需指定 `--independent`。复核已有报告时只执行最后一条并加上 `--replay`。

```bash
python -m datapilot.grpo.pool
python -m datapilot.grpo.preflight --independent --adapter artifacts/sft-v3/sft-v3-e2
python -m datapilot.grpo.reward_audit --independent --adapter artifacts/sft-v3/sft-v3-e2 --workers 3
```

## 退款配对题库与奖励预检

[grpo-refund-v2](data/manifests/grpo-refund-v2.jsonl) 包含 200 道独立训练题。单笔和累计两种口径、两种阈值方向与五种统计方式组成 20 个模板族。两份快照的订单、商品、明细和每单退款总额相同，split 将部分退款拆成两笔。[生成器](src/datapilot/grpo/paired.py) 用独立 Python 计算核验标准 SQL，并要求交换单笔与累计口径后只在 simple 上答对。这个筛选条件只验证题目能暴露错误。实际分歧要用模型生成的候选测量。

```powershell
python -X utf8 -m datapilot.grpo.paired
python -X utf8 -m datapilot.grpo.preflight --paired --adapter artifacts/sft-v3/sft-v3-e2
python -X utf8 -m datapilot.grpo.reward_audit --paired --adapter artifacts/sft-v3/sft-v3-e2 --workers 3
```

默认按族抽 20 题。采样和评分命令同时追加 `--train-order` 可预检训练器打乱后的前 20 题，结果独立保存。把两条命令的 `--paired` 换成 `--independent` 可检查旧版 500 题。复核已有评分时只运行评分命令并追加 `--replay`。预检使用固定权重，不模拟参数更新。检查同一候选的奖励分歧时也要看混合组数，整组全对变全错时仍没有组内相对优势。

### 在相同题目上对照采样温度

固定 SFT-v3-e2、每题 4 条候选和组种子。用 `--paired --train-order` 在训练顺序前 20 题比较温度。再把两条命令的 `--train-order` 同时换成 `--fresh`，从配对训练池排除旧分层预检和训练前 20 题，每个模板族再抽一题。新题仍共享模板，不能代表独立测试集表现。

```powershell
python -X utf8 -m datapilot.grpo.preflight --paired --train-order --temperature 1.2 --adapter artifacts/sft-v3/sft-v3-e2
python -X utf8 -m datapilot.grpo.reward_audit --paired --train-order --temperature 1.2 --adapter artifacts/sft-v3/sft-v3-e2 --workers 3
```

温度可选 0.8、1.0、1.1、1.2，默认 0.8 保留历史路径。其他温度在文件名中带有温度后缀。已有报告使用第二条命令追加 `--replay`，评分时核对采样参数与题序。输出的 `multi.mixed` 统计双快照奖励组内有对有错的题数，`executable_mixed` 仅统计去掉截断和执行失败后仍有对有错的组。两种奖励至少一组非常数且奖励向量不同的题数记为 `changed_groups`。原始评分文件沿用原结构。

训练入口也接受 `--temperature`，显式覆盖 study.yaml 温度时输出到带温度后缀的独立目录。分支对照应使用相同温度。

## D4 单卡 GRPO

从仓库根目录使用已安装训练依赖的 datapilot-rl 环境。准备本地基座 `artifacts/base` 和 `artifacts/sft-v3/sft-v3-e2`。[训练入口](src/datapilot/grpo/train_grpo.py) 校验基座、适配器和独立题库摘要，只更新已有 LoRA。两次运行分别从同一份 SFT 权重开始。

```powershell
python -X utf8 -m datapilot.grpo.train_grpo --branch multi --steps 1
python -X utf8 -m datapilot.grpo.train_grpo --branch single --steps 5
python -X utf8 -m datapilot.grpo.train_grpo --branch multi --steps 5
```

[study.yaml](configs/study.yaml) 指定清单、种子、候选数和共同预算。[grpo.yaml](configs/grpo.yaml) 指定适配器、学习率和显存相关参数。每步一题，4 条候选分 4 次反向传播。两分支都记录两份快照的评分，single 只用 simple 计算奖励，multi 要求两份都通过。β 为 0，不计算额外的参考模型 KL 项。

省略 `--steps` 执行 20 步，分别保存到 `artifacts/grpo-single-v1` 和 `artifacts/grpo-v1`。每 5 步保存模型，不保存优化器。短训目录追加 `-smoke-步数`。目录已存在时可用 `--attempt 2` 从原始 SFT 重新开始，保留之前的结果。每次运行查看 `run.json`、`rollouts.jsonl` 和 `training.json`，分别核对配置、候选和梯度等训练记录。全程权重未变时入口报错。用 `python -m datapilot.sft.eval_sft --adapter artifacts/grpo-v1` 复测开发集，单快照组替换目录即可。

训练默认沿用 grpo500-v1。训练命令追加 `--paired` 切换到配对题库，输出目录改为 `artifacts/grpo-refund-v2-single` 或 `artifacts/grpo-refund-v2-multi`，不会覆盖旧模型。

## K=8 五项实验

在 datapilot-rl 环境使用同一份 SFT-v3-e2、grpo-refund-v2、种子 42、温度 1.2 和学习率 5e-6。以下训练命令适用于新实验目录。保留已有产物时不要重新运行训练。每个分支独立加载起始模型。

```powershell
python -X utf8 -m datapilot.grpo.preflight --paired --train-order --temperature 1.2 --k 8 --adapter artifacts/sft-v3/sft-v3-e2
python -X utf8 -m datapilot.grpo.reward_audit --paired --train-order --temperature 1.2 --k 8 --adapter artifacts/sft-v3/sft-v3-e2 --workers 4
python -X utf8 -m datapilot.grpo.train_grpo --study-arm scale
python -X utf8 -m datapilot.grpo.train_grpo --study-arm dynamic
python -X utf8 -m datapilot.grpo.train_grpo --study-arm staged
python -X utf8 -m datapilot.grpo.train_grpo --study-arm single
python -X utf8 -m datapilot.grpo.eval_study
```

1. 用相同题序比较 K=4 和 K=8。候选数翻倍，分别报告每组多样性和总生成量。
2. dynamic 借用 DAPO 动态采样，按题序跳过双快照同分组，收满 20 个混合组后停止。最多采样 200 组。rollouts.jsonl 记录所有尝试，accepted 标明进入反向传播的组。保留 GRPO 损失。固定更新次数时生成预算和入选题目可能不同。
3. scale 按固定题序、双快照二值奖励跑 200 步，每 20 步保存。用这次运行的第 20 步作为所有短训的共同对照。
4. staged 使用离散奖励。拒绝、超时、截断及其他未识别失败给 0，未知列或歧义列给 0.05，执行成功但列数或类型不符给 0.1，结果行数或值错误给 0.2，仅 simple 正确给 0.4，两份都正确给 1。若执行失败则优先处理失败。比较行数在类型检查之前，结构奖励是近似指标。
5. single 使用 simple 的二值奖励。单快照和分阶段分支均跑 20 步。开发集用固定批次 10 逐题贪心解码，所有分支都要求双快照通过。同题、相同生成文本且结束状态相同的候选复用本次只读执行结果。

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

题库覆盖订单、订单明细、商品和退款四张表。金额使用整数分，退款记录关联到订单。各集合按模板族划分，共有 192 个模板族、2,120 道 SQL 题和 10 道澄清题。

| 集合 | SQL 题数 | 模板族 | 用途 |
|---|---:|---:|---|
| [训练集](data/manifests/train.jsonl) | 1,200 | 100 | 监督微调，保留原 160 题预检标记
| [独立 GRPO 训练集](data/manifests/grpo500-v1.jsonl) | 500 | 50 | 与 SFT 隔离的奖励预检和训练 |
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

### 本地推理服务与正式评测（eval-v1）

启动单卡推理服务（通过 `--adapter` 切换不同 LoRA，传 `base` 加载裸基座）：

```bash
python -X utf8 -m datapilot.serve --adapter artifacts/d4-k8-scale --port 8000
python -X utf8 -m datapilot.serve --adapter artifacts/d4-k8-scale --write-manifest artifacts/d4-k8-scale/manifest.json
python -X utf8 -m datapilot.serve --adapter artifacts/sft-v3/sft-v3-e2 --parity artifacts/d4-study-sft-dev.jsonl
```

按 [configs/eval.yaml](configs/eval.yaml) 对独立测试集（120 题）与挑战集（200 题）执行三快照正式评测及 2000 次模板族 Bootstrap 统计（支持 `--resume` 断点续跑和 `--analyze` 纯 CPU 重算）：

```bash
python -X utf8 -m datapilot.eval_release --run --analyze
python -X utf8 -m datapilot.eval_release --analyze
```

## 项目结构

```text
DataPilot-RL/
├── configs/
│   ├── sft.yaml              # LoRA 超参数、长度与小样本配置
│   ├── grpo.yaml             # GRPO 采样、奖励与预算配置
│   ├── eval.yaml             # eval-v1 正式测试集/挑战集评测清单
│   └── study.yaml            # 实验分组、随机种子、生成预算与训练步数规则
├── contracts/v1/             # SQL 生成接口的 JSON Schema 与请求、响应、错误样例
├── data/
│   ├── fixtures/             # 退款案例、反例、探针与快照登记
│   └── manifests/            # 冻结的题目、模板、种子和结果摘要
│       ├── train.jsonl       # 训练示范及 GRPO 采样标记
│       ├── grpo500-v1.jsonl  # 独立 GRPO 训练题
│       ├── grpo-refund-v2.jsonl # 退款配对 GRPO 训练题
│       ├── dev.jsonl         # 开发集 SQL 题与澄清题
│       ├── test.jsonl        # 独立测试集
│       └── challenge.jsonl   # 关联与聚合挑战集
├── src/datapilot/
│   ├── dataset.py            # 生成题目、重建 SQLite 快照
│   ├── benchmark.py          # 校验清单摘要、预测版本、提示与解码设置
│   ├── sft/                  # 监督微调
│   │   ├── sft_data.py       # 训练集分词、监督标签和重复样本检查
│   │   ├── train_sft.py      # LoRA 训练与逐轮权重保存
│   │   ├── eval_sft.py       # 重载适配器，生成并评测开发集 SQL
│   │   └── eval_epochs.py    # 比较各轮开发集 EX，选出最佳轮次
│   ├── grpo/                 # 强化学习准备与训练
│   │   ├── pool.py           # 生成与校验独立训练清单
│   │   ├── paired.py         # 退款配对训练题与控制变量校验
│   │   ├── preflight.py      # 按模板抽样并生成候选
│   │   ├── reward_audit.py   # 比较单快照与多快照奖励，统计混合组
│   │   ├── train_grpo.py     # GRPO 强化学习训练入口
│   │   ├── eval_study.py     # K=8 消融实验开发集复测
│   │   └── compare.py        # 对比不同模型的开发集错误与奖励分布
│   ├── prompts.py            # 组织问题、表结构和业务口径
│   ├── model.py              # 加载本地 Qwen 权重与适配器，逐题生成 SQL
│   ├── serve.py              # FastAPI 本地推理服务、版本清单与 Parity 核对
│   ├── executor.py           # 检查查询并限制 SQLite 执行权限与资源
│   ├── compare.py            # 按题目规则比较查询结果
│   ├── reward.py             # 合并多份快照的得分，保留失败原因
│   ├── evaluate.py           # 回放开发集输出，计算首次执行准确率
│   └── eval_release.py       # 独立测试集与挑战集正式评测与 Bootstrap 统计
├── tests/                    # 单元测试、回归测试与数据核对
├── artifacts/                # 本地模型和推理输出，Git 忽略
├── reports/                  # 本地评测与奖励报告，Git 忽略
├── pyproject.toml            # Python 包与评测依赖
└── README.md
```
