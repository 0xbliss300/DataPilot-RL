"""仅从标记为 GRPO 的训练题中分模板采样，离线复用同一批候选。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from time import perf_counter

from ..benchmark import (MANIFESTS, MAX_NEW_TOKENS, MODEL, REVISION, SEED,
                         TRAIN_DATA_VERSION, check_study, training_tasks)
from . import paired, pool
from ..dataset import digest
from ..model import adapter_identity, load_inference
from ..prompts import VERSION, prompt


def add_temperature(parser, default=0.8):
    """显式指定对照温度，默认保留已冻结的 0.8 和历史文件名。"""
    parser.add_argument("--temperature", type=float, choices=(0.8, 1.0, 1.1, 1.2), default=default)


def add_pool_args(parser):
    """保留原有默认清单，两个独立版本互斥。"""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--independent", action="store_true", help="使用独立 500 题清单")
    group.add_argument("--paired", action="store_true", help="使用退款配对 200 题清单")
    parser.add_argument("--train-order", action="store_true", help="按独立池训练顺序取前 20 题")
    parser.add_argument("--fresh", action="store_true", help="配对池中排除旧预检题号，每族抽一题")
    add_temperature(parser)
    parser.add_argument("--k", type=int, choices=(4, 8), default=K)


def paths(adapter=None, independent=False, use_pairs=False, train_order=False, fresh=False, temperature=0.8, k=4):
    """按适配器名区分同版训练集上的原始采样和报告。"""
    name = "base" if adapter is None else adapter.name
    if adapter is not None and name.lower() in ("", "base"):
        raise ValueError("适配器目录名不能与 Base 冲突")
    version = paired.VERSION if use_pairs else pool.VERSION if independent else TRAIN_DATA_VERSION
    stem = f"{name}-preflight-{version}"
    if train_order:
        stem += "-train-order"
    if fresh:
        stem += "-fresh"
    if temperature != PARAMS["temperature"]:
        stem += f"-t{temperature:.1f}"
    if k != K:
        stem += f"-k{k}"
    return Path(f"artifacts/{stem}.jsonl"), Path(f"reports/{stem}.json")


GROUPS = 20
K = 4
PARAMS = dict(do_sample=True, num_return_sequences=K, temperature=0.8,
              max_new_tokens=MAX_NEW_TOKENS, top_p=1.0, top_k=0, repetition_penalty=1.0)


def select_tasks(independent=False, use_pairs=False, train_order=False, fresh=False):
    """默认按族抽取，另可按独立池训练题序取样，不根据模型结果选题。"""
    families = defaultdict(list)
    if fresh and (not use_pairs or train_order):
        raise ValueError("--fresh 只能与 --paired 一起使用，不能同时指定 --train-order")
    tasks = paired.load_pool() if use_pairs else pool.load_pool() if independent else training_tasks(grpo=True)
    if fresh:
        # 仅按历史抽样题号排除，不读取候选或奖励。模板仍与原配对池共享。
        seen = {t["id"] for order in (False, True)
                for t in select_tasks(use_pairs=True, train_order=order)}
        tasks = [t for t in tasks if t["id"] not in seen]
    if train_order:
        if not (independent or use_pairs):
            raise ValueError("训练题序仅适用于独立题库")
        Random(SEED).shuffle(tasks)
        return tasks[:GROUPS]
    for task in tasks:
        families[task["template"]].append(task)
    rng = Random(SEED)
    return [rng.choice(families[key]) for key in rng.sample(sorted(families), GROUPS)]


def metadata(task, group, temperature=0.8, k=K):
    """绑定训练清单、题号、提示与每组采样种子，供离线核验。"""
    source = paired if task.get("db_family") == "paired_refunds" else pool if task["id"].startswith("rl_") else None
    return dict(id=task["id"], template=task["template"], model=MODEL, revision=REVISION,
                data_version=source.VERSION if source else TRAIN_DATA_VERSION,
                manifest_hash=source.HASH if source else MANIFESTS["train"],
                prompt_version=VERSION, prompt_hash=digest(prompt(task["question"])),
                selection_seed=SEED, group_seed=SEED + group,
                sampling=dict(PARAMS, temperature=temperature, num_return_sequences=k))


def main():
    """每题批量生成 K 条回答，按组保存原始文本、结束状态和耗时（毫秒）。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, help="LoRA 目录，默认使用 Base")
    add_pool_args(parser)
    args = parser.parse_args()
    adapter = args.adapter
    output, _ = paths(adapter, args.independent, args.paired, args.train_order, args.fresh, args.temperature, args.k)
    info = adapter_identity(adapter)
    import torch
    import yaml

    check_study()
    config = yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf8"))
    if (config["training"]["candidates"] != K or config["seeds"]["training"] != SEED
            or config["training"]["temperature"] != PARAMS["temperature"]):
        raise ValueError("采样预算与冻结配置不一致")
    if output.exists():
        raise FileExistsError(output)
    tasks = select_tasks(args.independent, args.paired, args.train_order, args.fresh)
    tokenizer, model, environment, stop_ids = load_inference(adapter)
    with output.open("x", encoding="utf8") as out:
        for group, task in enumerate(tasks):
            meta = metadata(task, group, args.temperature, args.k)
            torch.manual_seed(meta["group_seed"])
            messages = [{"role": "user", "content": prompt(task["question"])}]
            inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                    return_tensors="pt", return_dict=True).to("cuda")
            width = inputs.input_ids.shape[1]
            start = perf_counter()
            with torch.inference_mode():
                batch = model.generate(**inputs, **meta["sampling"])[:, width:].tolist()
            candidates = []
            for i, tokens in enumerate(batch):
                # 同批序列可能提前结束，不能把后续填充计入生成量。
                end = next((j for j, t in enumerate(tokens) if t in stop_ids), None)
                if end is not None:
                    tokens = tokens[:end+1]
                raw = tokenizer.decode(tokens, skip_special_tokens=True).strip()
                candidates.append(dict(index=i, raw=raw, complete=end is not None, tokens=len(tokens)))
            row = dict(**meta, **info, environment=environment, input_tokens=width, candidates=candidates,
                       elapsed_ms=round((perf_counter()-start)*1000, 2))
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            print(group+1, task["id"], flush=True)


if __name__ == "__main__":
    main()
