"""检查冻结训练集的对话格式、监督范围和重复示范，不加载模型权重。"""
from collections import Counter
from pathlib import Path
import json

from ..benchmark import DATA_VERSION, MANIFESTS, MAX_NEW_TOKENS, TRAIN_DATA_VERSION, check_study, training_tasks
from ..prompts import VERSION, prompt


def encode_example(task, tokenizer):
    """将一条训练题编码成未填充的因果语言模型样本，模板边界异常时拒绝训练。"""
    if task.get("split") != "train" or task.get("kind") != "sql":
        raise ValueError("只允许监督训练集 SQL 题")
    user = {"role": "user", "content": prompt(task["question"])}
    answer = {"role": "assistant", "content": task["gold_sql"]}
    prefix = tokenizer.apply_chat_template([user], tokenize=True, add_generation_prompt=True)
    sequence = tokenizer.apply_chat_template([user, answer], tokenize=True, add_generation_prompt=False)
    # 先核对实际模板前缀，避免在分词边界变化时掩掉 SQL 的第一个 token。
    start = len(prefix)
    if sequence[:start] != prefix:
        raise ValueError(f"{task['id']} 训练与推理提示不一致")
    eos = tokenizer.eos_token_id
    if eos is None or eos not in sequence[start:]:
        raise ValueError(f"{task['id']} 缺少回答结束标记")
    end = sequence.index(eos, start)
    if end == start or tokenizer.decode(sequence[start:end]) != task["gold_sql"]:
        raise ValueError(f"{task['id']} 回答无法完整还原")
    # Qwen 的结束标记之后还有换行。监督到 EOS 为止，标签位移由模型内部处理。
    ids = sequence[:end + 1]
    return dict(input_ids=ids, attention_mask=[1] * len(ids),
                labels=[-100] * start + ids[start:])


def audit(tasks, tokenizer):
    """统计监督长度（含 EOS）与重复问答。相同问题存在冲突答案时中止。"""
    pairs = Counter()
    answers = {}
    lengths = []
    targets = []
    for task in tasks:
        key = task["question"]
        if answers.setdefault(key, task["gold_sql"]) != task["gold_sql"]:
            raise ValueError(f"{task['id']} 同题存在不同标准 SQL，请复核")
        pairs[key] += 1
        sample = encode_example(task, tokenizer)
        lengths.append(len(sample["input_ids"]))
        targets.append(sum(label != -100 for label in sample["labels"]))
    return dict(data_version=TRAIN_DATA_VERSION, eval_data_version=DATA_VERSION,
                train_manifest=MANIFESTS["train"], prompt_version=VERSION, samples=len(tasks),
                template_families=len({t["template"] for t in tasks}),
                distinct_pairs=len(pairs), repeated={q: n for q, n in pairs.items() if n > 1},
                grpo=sum(t["grpo"] for t in tasks), max_sequence_tokens=max(lengths),
                max_answer_tokens=max(targets), over_generation_budget=sum(
                    n > MAX_NEW_TOKENS for n in targets))


if __name__ == "__main__":
    from transformers import AutoTokenizer

    check_study()
    tokenizer = AutoTokenizer.from_pretrained(Path("artifacts/base"), local_files_only=True)
    print(json.dumps(audit(training_tasks(), tokenizer), indent=2, ensure_ascii=False))
