"""使用只读文件执行器回放冻结开发集的预测。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sqlite3
from contextlib import closing
from tempfile import TemporaryDirectory
from .benchmark import PREDICTIONS, REPORT, check_predictions, read, sql_tasks
from .compare import compare
from .dataset import COLUMNS, compare_spec, digest, paired_records, populate, records
from .executor import Executor


def score(task, output):
    """在每份快照上核对单条候选，返回 EX 和逐份诊断。参考数据异常时抛错。"""
    if task["id"] != output["id"]:
        raise ValueError("Wrong task order")
    # 空集合上的 all 会返回真，缺少快照时不能给满分。
    expected = {"simple", "split"}
    if task["split"] in ("test", "challenge"):
        expected.add("held")
    names = [s["variant"] for s in task["snapshots"]]
    if set(names) != expected or len(names) != len(expected):
        raise ValueError(f"快照缺失、重复或未知: {task['id']}")
    sql = output["raw"].strip()
    fenced = re.fullmatch(r"```(?:sql|sqlite)?\s*(.*?)\s*```", sql, re.I | re.S)
    if fenced:
        sql = fenced[1]
    spec = compare_spec(task)
    details = {}
    with TemporaryDirectory() as folder:
        for snapshot in task["snapshots"]:
            name = snapshot["variant"]
            path = Path(folder) / f"{name}.db"
            if task.get("db_family") == "paired_refunds" and task["split"] == "train":
                tables = paired_records(task["seed"], name)
            else:
                tables = records(task["split"], task["seed"], name)
            if digest(tables) != snapshot["data_hash"]:
                raise ValueError("Snapshot drift")
            with closing(sqlite3.connect(path)) as db:
                populate(db, tables)
            executor = Executor({name: path}, permissions=COLUMNS, timeout_ms=2000)
            gold = executor.execute(name, task["gold_sql"])
            gold_rows = gold.rows if spec.ordered else sorted(gold.rows)
            if gold.status != "ok" or gold.truncated or digest(gold_rows) != snapshot["result_hash"]:
                raise ValueError(f"Invalid reference for {task['id']}")
            if not output["complete"]:
                details[name] = dict(matched=False, reason="TRUNCATED", status="skipped")
                continue
            actual = executor.execute(name, sql)
            result = compare(actual, gold, spec)
            details[name] = dict(matched=result.matched, reason=actual.error_code or result.reason,
                                 status=actual.status, elapsed_ms=actual.elapsed_ms)
    return dict(output, template=task["template"], sql=sql, parse_status="fenced" if fenced else "raw", snapshots=details,
                ex=int(all(x["matched"] for x in details.values())))


def evaluate(tasks, predictions, workers=1):
    """先校验整批预测，再按题目顺序返回评分。每道题使用独立临时数据库。"""
    if not tasks:
        raise ValueError("开发集为空")
    check_predictions(tasks, predictions)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(score, tasks, predictions))


def format_ex(rows):
    """按实际评测题数汇总 EX，每道题只计一次。"""
    correct = sum(row["ex"] for row in rows)
    return f"EX {correct}/{len(rows)} ({correct / len(rows):.2%})"


def main():
    """默认从原始预测生成报告，--replay 从公开报告重新执行且不写文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="核查已发布报告中的逐题结果")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--output", type=Path, help="另存新报告，拒绝覆盖已有文件")
    args = parser.parse_args()
    if args.replay and args.output:
        parser.error("--replay 不写入报告")
    target = args.output or REPORT
    if not args.replay and target.exists():
        parser.error(f"{target} 已存在，使用 --replay 核查或 --output 指定新文件")
    tasks = sql_tasks("dev")
    predictions = read(REPORT if args.replay else PREDICTIONS)
    rows = evaluate(tasks, predictions, args.workers)
    if args.replay:
        for old, new in zip(predictions, rows, strict=True):
            # 耗时会随机器负载波动，核对各快照的判分和错误类型。
            if old["ex"] != new["ex"] or outcomes(old) != outcomes(new):
                raise ValueError(f"回放结果不一致: {new['id']}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf8") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=out)
    totals = Counter(r["template"] for r in rows)
    correct = Counter(r["template"] for r in rows if r["ex"])
    for key, count in totals.items():
        print(key, correct[key], "/", count)
    print(format_ex(rows))


def outcomes(row):
    """提取按快照名索引的可复核结果，忽略运行耗时。"""
    return {k: (v["matched"], v["status"], v["reason"]) for k, v in row["snapshots"].items()}


if __name__ == "__main__":
    main()
