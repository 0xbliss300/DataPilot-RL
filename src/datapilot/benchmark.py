"""冻结题库的读取、预测版本绑定和断点检查。CPU 评测无需导入模型依赖。"""
import json
from pathlib import Path

from .dataset import digest
from .prompts import VERSION, prompt

DATA_VERSION = "d2-v2"
# 评测集（dev/test/challenge）继续沿用 d2-v2 冻结标识；训练集扩充至 1200 条后单独递增版本标识。
TRAIN_DATA_VERSION = "d2-v2-train1200"
MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
MAX_NEW_TOKENS = 256
SEED = 42
PREDICTIONS = Path(f"artifacts/base-outputs-{DATA_VERSION}.jsonl")
REPORT = Path(f"reports/base-dev-{DATA_VERSION}.jsonl")

# 保留扩充前的训练集版本、规模与摘要记录，便于后续复现 sft-v1（480 条 / 40 模板族）基线实验。
PREVIOUS_TRAIN_MANIFEST = {
    "version": "d2-v2",
    "samples": 480,
    "families": 40,
    "grpo_subset": 160,
    "sha256": "6775aec14a473b1cb016921c8785704d278f66c2954a1d9ef819e9f194b2f24c",
}

# 以解析后的记录计算摘要，换行符变化不影响 Windows 和 Linux 间复现。
MANIFESTS = {
    "train": "7525fac988f0a880d3afa38889fff62512508153bca3f34a989ad67ef32829d1",
    "dev": "25f5e1833d8d1b5d225c4a1388133ba7cda637c5b557409ea60acc8acaffb3f3",
    "test": "fb4262f8ce9bc8fc2c11ebbe28dc463d4d7bd5c33cc7575936d96dd28473270b",
    "challenge": "7f81c9d8e7b89cb701f18b1a46ec15f77dbd509346c197c74e0f72e027256207",
}


def read(path):
    """按文件顺序读取 JSONL，残缺记录触发解析错误。"""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()]


def sql_tasks(split, root=Path("data/manifests")):
    """校验完整清单后返回 SQL 题。未知划分或内容漂移时停止。"""
    expected = MANIFESTS[split]
    rows = read(root / f"{split}.jsonl")
    if digest(rows) != expected:
        raise ValueError(f"{DATA_VERSION} 清单与冻结内容不一致: {split}")
    return [row for row in rows if row["kind"] == "sql"]


def training_tasks(*, grpo=False):
    """返回完整训练集或已标记的 GRPO 子集，保留原题号、种子和样本权重。"""
    tasks = sql_tasks("train")
    return [t for t in tasks if not grpo or t["grpo"]]


def split_identity(task, split):
    """生成指定切分 SQL 题的预测标识，防止跨切分、改题或换解码混用。"""
    if split not in ("dev", "test", "challenge"):
        raise ValueError(f"不支持的评测切分: {split}")
    if task["split"] != split or task["kind"] != "sql":
        raise ValueError(f"仅接受 {split} 切分的 SQL 题")
    return dict(id=task["id"], model=MODEL, revision=REVISION, data_version=DATA_VERSION,
                manifest_hash=MANIFESTS[split], prompt_version=VERSION,
                prompt_hash=digest(prompt(task["question"])), decoding="greedy",
                max_new_tokens=MAX_NEW_TOKENS, seed=SEED)


def identity(task):
    """生成开发集预测标识，防止同题号、不同问题或解码设置混用。"""
    if task["split"] != "dev" or task["kind"] != "sql":
        raise ValueError("Base 基线只接受开发集 SQL 题")
    return split_identity(task, "dev")


def check_split_predictions(tasks, rows, split, *, partial=False):
    """核对指定切分的逐题顺序、来源与输出类型。"""
    if len(rows) > len(tasks) or (not partial and len(rows) != len(tasks)):
        raise ValueError(f"{split} 切分应有 {len(tasks)} 条预测，实际 {len(rows)} 条")
    for task, row in zip(tasks, rows):
        for key, value in split_identity(task, split).items():
            if row.get(key) != value:
                raise ValueError(f"{task['id']} 预测不匹配: {key}")
        if type(row.get("complete")) is not bool or not isinstance(row.get("raw"), str):
            raise ValueError(f"{task['id']} 预测格式错误")


def check_predictions(tasks, rows, *, partial=False):
    """核对逐题顺序、来源与输出类型。仅推理恢复时允许完整前缀。"""
    if len(rows) > len(tasks) or (not partial and len(rows) != len(tasks)):
        raise ValueError(f"开发集应有 {len(tasks)} 条预测，实际 {len(rows)} 条")
    for task, row in zip(tasks, rows):
        for key, value in identity(task).items():
            if row.get(key) != value:
                raise ValueError(f"{task['id']} 预测不匹配: {key}")
        if type(row.get("complete")) is not bool or not isinstance(row.get("raw"), str):
            raise ValueError(f"{task['id']} 预测格式错误")


def check_study(path=Path("configs/study.yaml")):
    """核对预登记的版本、题量和 Base 预算，避免配置变化后沿用旧实验标识。"""
    # PyYAML 随 Transformers 安装。纯 CPU 报告回放只需冻结标识和标准库。
    import yaml

    config = yaml.safe_load(path.read_text(encoding="utf8"))
    dev = sql_tasks("dev")
    train = sql_tasks("train")
    counts = dict(train=len(train), grpo_subset=sum(t["grpo"] for t in train),
                  dev_sql=len(dev), dev_clarify=len(read("data/manifests/dev.jsonl")) - len(dev),
                  test=len(sql_tasks("test")), challenge=len(sql_tasks("challenge")))
    if config["splits"] != counts:
        raise ValueError(f"配置题量与实际清单不同: {counts}")
    generation = config["generation"]
    if (config["version"] != DATA_VERSION
            or config.get("train_version") != TRAIN_DATA_VERSION
            or config["model"] != MODEL
            or config["seeds"]["data"] != SEED or generation["max_new_tokens"] != MAX_NEW_TOKENS
            or generation["decoding"] != "greedy" or generation["attempts"]["A"] != 1):
        raise ValueError("预登记配置与冻结的 Base 实验不一致，请核对版本和解码预算")
