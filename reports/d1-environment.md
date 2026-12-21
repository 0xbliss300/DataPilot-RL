# D1 环境与验收记录

## SQL 评测

Windows、Conda 环境 datapilot-rl，Python 3.11.18，SQLite 3.54.1，SQLGlot 27.29.0。使用项目根目录的可编辑安装。测试无需加载模型。

| 验收项 | 实际结果 |
|---|---|
| 候选 A | 双退款 0、单退款 1、两单退款 0，总分 0 |
| 候选 B | 三次均为 1，总分 1 |
| 写入拒绝 | 3 次请求，0 次执行，另有测试核验文件内容不变 |
| 训练侧审计 | 重复关联 7700 / 15700，连接丢行 4200 / NULL，月份边界 600 / 1300，等额误去重 1800 / 900。每对先列正确值，单位为分 |
| 用途隔离 | 训练奖励 3 份、训练审计 4 份、独立探针 1 份。隐藏评测仅登记用途，D2 冻结题库 |

[逐项测试输出](d1-tests.txt) · [逐快照结果及反例](d1-results.json)

## DB-GPT

上游为 [eosphoros-ai/DB-GPT](https://github.com/eosphoros-ai/DB-GPT/tree/95e9ea01b2e6250d387f4219fdc1f22c9f22f422)。提交 95e9ea01b2e6250d387f4219fdc1f22c9f22f422，分支 feature/datapilot-v1。采用浅克隆与稀疏检出，包含 packages/dbgpt-core、packages/dbgpt-ext 和 examples/agents。应用使用独立环境 datapilot-agent。

### 接入位置

以下行号对应固定提交的 packages/dbgpt-core/src/dbgpt/agent/。

| 阶段 | 位置及行为 | 后续接入要求 |
|---|---|---|
| 组装 | 仓库根目录 examples/agents/sql_agent_dialogue_example.py 第 30–63 行绑定模型、SQLite 资源及会话 | 每次请求新建会话 |
| 模型 | core/base_agent.py 第 688、713 行调用 thinking，第 941 行调用 llm_client.create | 统计实际模型调用，避免外层与客户端重复重试 |
| 动作 | expand/data_scientist_agent.py 第 72–80 行绑定 ChartAction，expand/actions/chart_action.py 第 163 行 query_to_df 执行查询 | 用受限执行器替换，保留首次结果 |
| 校验 | core/base_agent.py 第 803 行 verify，expand/data_scientist_agent.py 第 134 行再次调用 database.query 并将零行判失败 | 校验复用首次结果，合法空表直接结束 |

检查脚本读取上游示例中的导入语句，验证实际加载的类、函数和源码目录。未运行示例中的 tracer 初始化和远端模型调用。模拟问数与真实会话分别属于 D2 和 D5。

### 导入验收

[SQL 示例与 SQLite 连接器导入结果](d1-imports.txt) 共 10 项，两个 Conda 环境的 pip check 均通过。Python 3.11.18，dbgpt 与 dbgpt-ext 均为 0.8.3，从同一提交的本地源码加载。使用上游锁文件的 MCP 1.27.2、httpx-sse 0.4.0 和 cachetools 5.5.2，避免新版本缺少导入项或与 Pydantic 字段检查冲突。

从 DB-GPT 仓库根目录复查当前环境。

~~~cmd
conda activate datapilot-agent
python -X utf8 examples/agents/datapilot/check_environment.py
python -m pip check
~~~

在新的 Windows Python 3.11 环境安装时，先检出上述固定提交，从仓库根目录运行以下命令。依赖快照仅覆盖本次 SQL Agent 预检。

~~~cmd
python -m pip install -r examples/agents/datapilot/requirements-win-py311.txt -e packages/dbgpt-core -e packages/dbgpt-ext
~~~
