"""对同一批训练候选执行一次双快照评分，比较单快照与多快照的组内信号。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from ..benchmark import MANIFESTS, TRAIN_DATA_VERSION, read, training_tasks
from ..evaluate import score
from ..model import adapter_identity, check_adapter
from .preflight import K, add_pool_args, metadata, paths, select_tasks


def validate(tasks, groups, info=None):
    """拒绝缺题、错序、重复索引及采样配置漂移，保留模型自然生成的重复文本。"""
    if not tasks or len(tasks) != len(groups):
        raise ValueError("采样组数量不完整")
    for i, (task, group) in enumerate(zip(tasks, groups, strict=True)):
        if any(group.get(k) != v for k, v in metadata(task, i).items()):
            raise ValueError(f"采样来源不一致: {task['id']}")
        check_adapter(group, info)
        candidates = group["candidates"]
        if [c["index"] for c in candidates] != list(range(K)):
            raise ValueError(f"候选缺失或错序: {task['id']}")
        for c in candidates:
            if type(c["complete"]) is not bool or not isinstance(c["raw"], str):
                raise ValueError("候选格式异常")


def group_stats(groups):
    """按题统计二值奖励的全对、全错、混合组；同时统计各候选对总正奖励的贡献。"""
    stats = {}
    for key in ("single", "multi"):
        totals = [sum(c[key] for c in g["candidates"]) for g in groups]
        stats[key] = dict(positive=sum(totals), all_wrong=totals.count(0),
                          mixed=sum(0 < n < K for n in totals), all_correct=totals.count(K))
    # 同一候选在两个快照都报未知列时只计一次，分母包含截断候选。
    rows = [c for g in groups for c in g["candidates"]]
    stats.update(groups=len(groups), candidates=len(rows),
                 unknown_column=sum("unknown_column" in c.get("reasons", {}).values() for c in rows),
                 disagreements=sum(c["single"] != c["multi"] for c in rows))
    return stats


def grade(task, group):
    """同一候选仅走一次受限评测。单快照取 simple，多快照取全部通过。"""
    candidates = []
    for c in group["candidates"]:
        result = score(task, dict(id=task["id"], raw=c["raw"], complete=c["complete"]))
        snapshots = result["snapshots"]
        single = int(snapshots["simple"]["matched"])
        candidates.append(dict(c, single=single, multi=result["ex"],
                               reasons={name: s["reason"] for name, s in snapshots.items()}))
    return dict(group, candidates=candidates)


def audit(groups, workers, info=None, independent=False, use_pairs=False, train_order=False):
    """回放训练样本，返回按题诊断、重复样本计数和控制反例。"""
    from data.fixtures.controlled import diagnose

    tasks = select_tasks(independent, use_pairs, train_order)
    validate(tasks, groups, info)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        graded = list(pool.map(grade, tasks, groups))
    pairs = Counter((t["question"], t["gold_sql"]) for t in training_tasks())
    weights = dict(data_version=TRAIN_DATA_VERSION, manifest_hash=MANIFESTS["train"],
                   samples=sum(pairs.values()), distinct=len(pairs),
                   repeats=[dict(question=q, count=n) for (q, sql), n in pairs.items() if n > 1])
    return dict(summary=group_stats(graded), groups=graded, controls=diagnose(), sft=weights)


def main():
    """生成独立报告，或从既有报告重新执行核对，保留历史原件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--adapter", type=Path, help="与采样阶段相同的 LoRA 目录")
    add_pool_args(parser)
    args = parser.parse_args()
    selection = (args.independent, args.paired, args.train_order)
    raw, target = paths(args.adapter, *selection)
    info = adapter_identity(args.adapter)
    if args.replay:
        old = json.loads(target.read_text(encoding="utf8"))
        report = audit(old["groups"], args.workers, info, *selection)
        if report != old:
            raise ValueError("复查结果与保存的报告不符")
    else:
        if target.exists():
            parser.error("已有报告，请使用 --replay")
        report = audit(read(raw), args.workers, info, *selection)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf8") as out:
            print(json.dumps(report, ensure_ascii=False, indent=2), file=out)
    print(report["summary"])


if __name__ == "__main__":
    main()
