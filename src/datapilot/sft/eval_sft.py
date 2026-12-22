"""对全量 SFT 适配器执行冻结开发集生成和双快照评分。"""
import argparse
import json
from pathlib import Path

from ..benchmark import DATA_VERSION, check_study, read, sql_tasks
from ..evaluate import evaluate, format_ex
from ..model import generate_dev


def main():
    """每题一次生成。允许断点续跑，已有报告不覆盖。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="从已有预测继续或重新评分")
    args = parser.parse_args()
    check_study()
    tasks = sql_tasks("dev")
    adapter = Path("artifacts/sft-v1")
    name = f"{adapter.name}-dev-{DATA_VERSION}.jsonl"
    raw = adapter.parent / name
    report = Path("reports") / name
    if report.exists() and not args.resume:
        parser.error(f"{report} 已存在，使用 --resume 核对并重新评分")
    generate_dev(tasks, raw, args.resume, adapter)
    rows = evaluate(tasks, read(raw), workers=2)
    if not report.exists():
        report.parent.mkdir(parents=True, exist_ok=True)
        with report.open("x", encoding="utf8") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=out)
        print("逐题报告", report)
    else:
        print("已重新评分，保留原报告", report)
    print("SFT 双快照", format_ex(rows))


if __name__ == "__main__":
    main()
