"""在同一进程按相同批次复测 K=8 实验的开发集双快照 EX。"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from ..benchmark import MAX_NEW_TOKENS, check_predictions, check_study, identity, read, sql_tasks
from ..evaluate import score
from ..model import adapter_identity, check_adapter, load_inference
from ..prompts import prompt

ADAPTERS = {
    "sft": Path("artifacts/sft-v3/sft-v3-e2"),
    "fixed20": Path("artifacts/d4-k8-scale/checkpoint-20"),
    "scale200": Path("artifacts/d4-k8-scale"),
    "dynamic20": Path("artifacts/d4-k8-dynamic"),
    "staged20": Path("artifacts/d4-k8-staged"),
    "single20": Path("artifacts/d4-k8-single"),
}


def trim(tokens, stops):
    """保留第一枚结束标记，去掉批内等待产生的填充。"""
    for i, token in enumerate(tokens):
        if token in stops:
            return tokens[:i+1], True
    return tokens, False


def predict(tasks, tokenizer, model, env, stops, info):
    """固定批量 10，每题贪心生成一次，不读取标签。"""
    import torch

    for offset in range(0, len(tasks), 10):
        batch = tasks[offset:offset+10]
        messages = [[dict(role="user", content=prompt(t["question"]))] for t in batch]
        inputs = tokenizer.apply_chat_template(messages, padding=True, add_generation_prompt=True,
                                                return_tensors="pt", return_dict=True).to("cuda")
        width = inputs.input_ids.size(1)
        with torch.inference_mode():
            outputs = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
        for task, row in zip(batch, outputs[:, width:].tolist(), strict=True):
            tokens, complete = trim(row, stops)
            yield dict(**identity(task), **info, environment=env, batch_size=10, complete=complete,
                       tokens=len(tokens), raw=tokenizer.decode(tokens, skip_special_tokens=True).strip())


def main():
    """重载每个适配器，校验原始预测并按题号、文本和完成状态复用本次执行结果。"""
    check_study()
    tasks = sql_tasks("dev")
    tokenizer, model, env, stops = load_inference(ADAPTERS["sft"])
    tokenizer.padding_side = "left"
    cache = {}
    for name, adapter in ADAPTERS.items():
        info = adapter_identity(adapter)
        if name != "sft":
            model.load_adapter(str(adapter), adapter_name=name, local_files_only=True)
            model.set_adapter(name)
            model.eval()
        raw = Path(f"artifacts/d4-study-{name}-dev.jsonl")
        target = Path(f"reports/d4-study-{name}-dev.jsonl")
        if not raw.exists():
            rows = list(predict(tasks, tokenizer, model, env, stops, info))
            with raw.open("x", encoding="utf8") as out:
                for r in rows:
                    print(json.dumps(r, ensure_ascii=False), file=out)
        rows = read(raw)
        check_predictions(tasks, rows)
        for r in rows:
            check_adapter(r, info)
            if r.get("batch_size") != 10:
                raise ValueError("开发集批次不一致")

        def evaluate_one(task, row):
            key = (task["id"], row["raw"], row["complete"])
            if key not in cache:
                result = score(task, row)
                cache[key] = {k: result[k] for k in ("template", "sql", "parse_status", "snapshots", "ex")}
            return {**row, **cache[key]}

        with ThreadPoolExecutor(max_workers=3) as workers:
            scored = list(workers.map(evaluate_one, tasks, rows))
        if target.exists():
            old = read(target)
            check_predictions(tasks, old)
            for r, previous in zip(scored, old, strict=True):
                check_adapter(previous, info)
                if any(r[k] != previous[k] for k in ("raw", "complete", "ex")):
                    raise ValueError("已有开发集报告与重新执行结果不同")
        else:
            with target.open("x", encoding="utf8") as out:
                for r in scored:
                    print(json.dumps(r, ensure_ascii=False), file=out)
        print(name, sum(r["ex"] for r in scored), len(scored), flush=True)


if __name__ == "__main__":
    main()
