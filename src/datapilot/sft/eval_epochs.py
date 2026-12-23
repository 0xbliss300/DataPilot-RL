"""独立加载每轮 LoRA，按冻结开发集的双快照 EX 选优。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from ..benchmark import DATA_VERSION, check_predictions, read, sql_tasks
from ..model import adapter_identity, check_adapter
from .train_sft import epoch_path


def best_epochs(results):
    """返回所有并列最高轮次。所有轮次使用同一份完整开发集。"""
    top = max(row["correct"] for row in results)
    return [row["epoch"] for row in results if row["correct"] == top]


def evaluate_run(run):
    """逐轮复用独立推理进程，断点续跑时校验权重与报告来源。"""
    log = json.loads((run / "training.json").read_text(encoding="utf8"))
    tasks = sql_tasks("dev")
    results = []
    for epoch in range(1, log["config"]["epochs"] + 1):
        adapter = epoch_path(run, epoch)
        subprocess.run([sys.executable, "-X", "utf8", "-m", "datapilot.sft.eval_sft",
                        "--adapter", str(adapter), "--resume"], check=True)
        report = Path("reports") / f"{adapter.name}-dev-{DATA_VERSION}.jsonl"
        rows = read(report)
        check_predictions(tasks, rows)
        info = adapter_identity(adapter)
        for row in rows:
            check_adapter(row, info)
        history = [h for h in log["history"] if "loss" in h and epoch-1 < h["epoch"] <= epoch]
        results.append(dict(epoch=epoch, step=history[-1]["step"], **info,
                            mean_logged_loss=sum(h["loss"] for h in history) / len(history),
                            correct=sum(r["ex"] for r in rows), total=len(rows),
                            errors=Counter(r["template"] for r in rows if not r["ex"]),
                            report=report.as_posix()))
    summary = dict(results=results, best_epochs=best_epochs(results))
    target = run / "dev-summary.json"
    if target.exists():
        if json.loads(target.read_text(encoding="utf8")) != summary:
            raise ValueError("与已有逐轮汇总不一致")
    else:
        with target.open("x", encoding="utf8") as out:
            json.dump(summary, out, ensure_ascii=False, indent=2)
    print("双快照 EX 最高轮次", summary["best_epochs"], target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    evaluate_run(parser.parse_args().run)
