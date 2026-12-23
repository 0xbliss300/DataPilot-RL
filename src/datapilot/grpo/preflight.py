"""仅从标记为 GRPO 的训练题中分模板采样，离线复用同一批候选。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from time import perf_counter

from ..benchmark import (MANIFESTS, MAX_NEW_TOKENS, MODEL, REVISION, SEED,
                         TRAIN_DATA_VERSION, check_study, training_tasks)
from . import pool
from ..dataset import digest
from ..model import adapter_identity, load_inference
from ..prompts import VERSION, prompt


def paths(adapter=None, independent=False):
    """按适配器名区分同版训练集上的原始采样和报告。"""
    name = "base" if adapter is None else adapter.name
    if adapter is not None and name.lower() in ("", "base"):
        raise ValueError("适配器目录名不能与 Base 冲突")
    version = pool.VERSION if independent else TRAIN_DATA_VERSION
    stem = f"{name}-preflight-{version}"
    return Path(f"artifacts/{stem}.jsonl"), Path(f"reports/{stem}.json")


GROUPS = 20
K = 4
PARAMS = dict(do_sample=True, num_return_sequences=K, temperature=0.8,
              max_new_tokens=MAX_NEW_TOKENS, top_p=1.0, top_k=0, repetition_penalty=1.0)


def select_tasks(independent=False):
    """固定种子无放回抽取 20 个模板族，各取一题，不根据模型结果选题。"""
    families = defaultdict(list)
    for task in (pool.load_pool() if independent else training_tasks(grpo=True)):
        families[task["template"]].append(task)
    rng = Random(SEED)
    return [rng.choice(families[key]) for key in rng.sample(sorted(families), GROUPS)]


def metadata(task, group):
    """绑定训练清单、题号、提示与每组采样种子，供离线核验。"""
    independent = task["id"].startswith("rl_")
    return dict(id=task["id"], template=task["template"], model=MODEL, revision=REVISION,
                data_version=pool.VERSION if independent else TRAIN_DATA_VERSION,
                manifest_hash=pool.HASH if independent else MANIFESTS["train"],
                prompt_version=VERSION, prompt_hash=digest(prompt(task["question"])),
                selection_seed=SEED, group_seed=SEED + group, sampling=PARAMS)


def main():
    """每题批量生成四条回答，按组保存原始文本、结束状态和耗时（毫秒）。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, help="LoRA 目录，默认使用 Base")
    parser.add_argument("--independent", action="store_true", help="使用独立 500 题清单")
    args = parser.parse_args()
    adapter = args.adapter
    output, _ = paths(adapter, args.independent)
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
    tasks = select_tasks(args.independent)
    tokenizer, model, environment, stop_ids = load_inference(adapter)
    with output.open("x", encoding="utf8") as out:
        for group, task in enumerate(tasks):
            meta = metadata(task, group)
            torch.manual_seed(meta["group_seed"])
            messages = [{"role": "user", "content": prompt(task["question"])}]
            inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                    return_tensors="pt", return_dict=True).to("cuda")
            width = inputs.input_ids.shape[1]
            start = perf_counter()
            with torch.inference_mode():
                batch = model.generate(**inputs, **PARAMS)[:, width:].tolist()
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
