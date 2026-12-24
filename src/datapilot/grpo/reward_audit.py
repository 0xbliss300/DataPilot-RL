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


def validate(tasks, groups, info=None, temperature=0.8, k=K):
    """拒绝缺题、错序、重复索引及采样配置漂移，保留模型自然生成的重复文本。"""
    if not tasks or len(tasks) != len(groups):
        raise ValueError("采样组数量不完整")
    for i, (task, group) in enumerate(zip(tasks, groups, strict=True)):
        if any(group.get(key) != v for key, v in metadata(task, i, temperature, k).items()):
            raise ValueError(f"采样来源不一致: {task['id']}")
        check_adapter(group, info)
        candidates = group["candidates"]
        if [c["index"] for c in candidates] != list(range(k)):
            raise ValueError(f"候选缺失或错序: {task['id']}")
        for c in candidates:
            if type(c["complete"]) is not bool or not isinstance(c["raw"], str):
                raise ValueError("候选格式异常")


def group_stats(groups):
    """按题统计二值奖励的全对、全错、混合组；同时统计各候选对总正奖励的贡献。"""
    stats = {}
    sizes = {len(g["candidates"]) for g in groups}
    if len(sizes) != 1 or not sizes.issubset({4, 8}):
        raise ValueError("组大小不一致或不受支持")
    k = sizes.pop()
    for key in ("single", "multi"):
        totals = [sum(c[key] for c in g["candidates"]) for g in groups]
        stats[key] = dict(positive=sum(totals), all_wrong=totals.count(0),
                          mixed=sum(0 < n < k for n in totals), all_correct=totals.count(k))
    # 同一候选在两个快照都报未知列时只计一次，分母包含截断候选。
    rows = [c for g in groups for c in g["candidates"]]
    stats.update(groups=len(groups), candidates=len(rows),
                 unknown_column=sum("unknown_column" in c.get("reasons", {}).values() for c in rows),
                 disagreements=sum(c["single"] != c["multi"] for c in rows))
    return stats


def diversity(groups):
    """比较二值奖励向量。仅靠执行失败产生的混合组单独计数。"""
    stats = group_stats(groups)
    changed = executable_mixed = truncated = unique = 0
    # 只计两个快照都能完整执行并进入结果比较的候选。
    compared = {"match", "row_count", "column_count", "invalid_row", "value_or_order", "key_mismatch"}
    for group in groups:
        rows = group["candidates"]
        single = [c["single"] for c in rows]
        multi = [c["multi"] for c in rows]
        # 两个常数向量中心化后都是零，不贡献分支差异。
        changed += single != multi and (len(set(single)) > 1 or len(set(multi)) > 1)
        valid = {c["multi"] for c in rows if c["complete"] and
                 all(c["reasons"][key] in compared for key in ("simple", "split"))}
        executable_mixed += len(valid) == 2
        truncated += sum(not c["complete"] for c in rows)
        unique += len({c["raw"].strip() for c in rows})
    return dict(stats, changed_groups=changed, executable_mixed=executable_mixed,
                truncated=truncated, distinct_within_groups=unique)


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


def audit(groups, workers, info=None, independent=False, use_pairs=False, train_order=False,
          fresh=False, temperature=0.8, k=K):
    """回放训练样本，返回按题诊断、重复样本计数和控制反例。"""
    from data.fixtures.controlled import diagnose

    tasks = select_tasks(independent, use_pairs, train_order, fresh)
    validate(tasks, groups, info, temperature, k)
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
    selection = (args.independent, args.paired, args.train_order, args.fresh, args.temperature, args.k)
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
    print(diversity(report["groups"]))


if __name__ == "__main__":
    main()
