"""对全量 SFT 适配器执行冻结开发集生成和双快照评分。"""
import argparse
import json
from pathlib import Path

from ..benchmark import DATA_VERSION, check_study, read, sql_tasks
from ..evaluate import evaluate, format_ex, outcomes
from ..model import generate_dev

DEFAULT_ADAPTER = Path("artifacts/sft-v2")


def main():
    """每题一次生成。支持通过 --adapter 独立评测不同训练版本，保留原始 sft-v1 基线。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER,
                        help="LoRA 适配器目录（默认 artifacts/sft-v2，可指定 artifacts/sft-v1 复测基线）")
    parser.add_argument("--resume", action="store_true", help="从已有预测继续或重新评分")
    args = parser.parse_args()
    check_study()
    tasks = sql_tasks("dev")
    adapter = args.adapter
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
        for old, new in zip(read(report), rows, strict=True):
            if (any(old.get(k) != v for k, v in new.items() if k != "snapshots")
                    or outcomes(old) != outcomes(new)):
                raise ValueError(f"已有报告与本次复评不一致: {new['id']}")
        print("已重新评分，保留原报告", report)
    print("SFT 双快照", format_ex(rows))


if __name__ == "__main__":
    main()
