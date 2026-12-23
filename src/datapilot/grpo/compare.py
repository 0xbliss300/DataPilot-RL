"""核对同一模型的开发集和奖励报告，输出 Markdown 对照表。"""
import argparse
from collections import Counter
import json
from pathlib import Path

from ..benchmark import DATA_VERSION, check_predictions, read, sql_tasks
from ..model import adapter_identity, check_adapter
from .preflight import paths, select_tasks
from .reward_audit import group_stats, validate


def failures(rows):
    """每道错题计一次，两个快照的不同失败原因合并显示。"""
    errors = Counter()
    for row in rows:
        if not row["ex"]:
            reasons = {s["reason"] for s in row["snapshots"].values() if not s["matched"]}
            errors["+".join(sorted(reasons))] += 1
    return errors


def summarize(adapter):
    """校验固定题序、解码和权重绑定，返回开发集与训练候选的分母和计数。"""
    info = adapter_identity(adapter)
    name = info.get("adapter", "base")
    rows = read(Path("reports") / f"{name}-dev-{DATA_VERSION}.jsonl")
    check_predictions(sql_tasks("dev"), rows)
    for row in rows:
        check_adapter(row, info)
    _, report = paths(adapter)
    groups = json.loads(report.read_text(encoding="utf8"))["groups"]
    validate(select_tasks(), groups, info)
    stats = group_stats(groups)
    n, m = stats["groups"], stats["candidates"]
    errors = "、".join(f"{key} × {count}" for key, count in failures(rows).most_common())
    return [name, f"{sum(row['ex'] for row in rows)}/{len(rows)}", errors or "无",
            f"{stats['single']['mixed']}/{n}", f"{stats['multi']['mixed']}/{n}",
            f"{stats['unknown_column']}/{m}", f"{stats['disagreements']}/{m}"]


def main():
    """读取已评分的报告，不加载模型也不重新执行 SQL。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapters", type=Path, nargs="+", help="一个或多个 LoRA 适配器目录")
    rows = [summarize(path) for path in [None, *parser.parse_args().adapters]]
    print("| 模型 | 开发集 EX | 开发集错误 | 单快照混合组 | 双快照混合组 | 未知列候选 | 评分分歧 |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
