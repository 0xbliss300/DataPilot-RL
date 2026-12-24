"""从冻结的 SFT-v3-e2 继续训练单快照或双快照 GRPO。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
import math
from pathlib import Path
from random import Random
from statistics import pvariance
from time import perf_counter

from ..benchmark import MODEL, REVISION, check_study
from ..model import adapter_identity, load_base
from ..prompts import VERSION, prompt
from . import paired, pool
from .preflight import add_temperature
from .reward_audit import grade


def examples(tasks, tokenizer, seed):
    """按固定题序构建 TRL 文本输入。答案和快照仅供评分端使用。"""
    rows = []
    for task in tasks:
        messages = [{"role": "user", "content": prompt(task["question"])}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        rows.append({"task_id": task["id"], "prompt": text})
    Random(seed).shuffle(rows)
    return rows


def score_batch(tasks, ids, texts, tokens, eos, workers):
    """按各自题号并行回放候选，返回与输入等长同序的两种奖励及诊断。"""
    def evaluate(item):
        i, (key, text, sequence) = item
        candidate = dict(index=i, raw=text, tokens=len(sequence),
                         complete=bool(sequence) and sequence[-1] == eos)
        return grade(tasks[key], {"candidates": [candidate]})["candidates"][0]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(evaluate, enumerate(zip(ids, texts, tokens, strict=True))))


def staged_reward(candidate):
    """按受限执行器诊断给最高达到的档位，拒绝、超时和截断均不给分。"""
    if not candidate["complete"]:
        return 0.0
    if candidate["multi"]:
        return 1.0
    reasons = set(candidate["reasons"].values())
    compared = {"match", "value_or_order", "row_count", "column_count", "invalid_row"}
    if not reasons <= compared:
        return 0.05 if reasons <= {"unknown_column", "ambiguous_column"} else 0.0
    if candidate["single"]:
        return 0.4
    if reasons & {"column_count", "invalid_row"}:
        return 0.1
    return 0.2


def make_reward(tasks, rows, branch, eos, workers, k, output, dynamic=False):
    """创建单卡回调。要求每次生成恰好一整组，防止 TRL 跨题归一化。"""
    history = []
    attempts = []

    def sql_reward(prompts, completions, completion_ids, task_id, trainer_state, **kwargs):
        step = trainer_state.global_step
        expected = rows[len(attempts)]
        if (step != len(history) or task_id != [expected["task_id"]] * k
                or prompts != [expected["prompt"]] * k):
            raise ValueError("候选题序或分组异常")
        start = perf_counter()
        candidates = score_batch(tasks, task_id, completions, completion_ids, eos, workers)
        rewards = [staged_reward(c) if branch == "staged" else c[branch] for c in candidates]
        accepted = not dynamic or len(set(rewards)) > 1
        record = dict(step=step+1, attempt=len(attempts)+1, accepted=accepted,
                      task_id=task_id[0], rewards=rewards,
                      variance=pvariance(rewards), mixed=len(set(rewards)) > 1,
                      truncated=sum(not c["complete"] for c in candidates),
                      tokens=sum(c["tokens"] for c in candidates),
                      scoring_seconds=perf_counter()-start)
        attempts.append(record)
        if accepted:
            history.append(record)
        with (output / "rollouts.jsonl").open("a", encoding="utf8") as out:
            print(json.dumps(dict(record, candidates=candidates), ensure_ascii=False), file=out)
        return rewards

    sql_reward.attempts = attempts
    return sql_reward, history


def study_options(config, study, arm):
    """固定其他超参，长跑第 20 步作为其他分支的共同对照。"""
    spec = config["study_v2"]
    steps = spec["scale_steps"] if arm == "scale" else spec["control_steps"]
    k, micro = spec["candidates"], spec["micro"]
    plan = dict(study["training"], candidates=k, target_updates=spec["scale_steps"],
                checkpoint_interval=spec["control_steps"], temperature=spec["temperature"])
    opts = settings(dict(config, per_device_train_batch_size=micro,
                         gradient_accumulation_steps=k//micro), dict(study, training=plan), steps, True)
    if not steps <= spec["dynamic_max_groups"] <= plan["paired_samples"]:
        raise ValueError("题目预算超出配对池")
    return opts


def settings(config, study, steps, use_pairs=False):
    """验证独立清单、起始权重和单卡预算，返回 TRL 参数。"""
    plan = study["training"]
    k = plan["candidates"]
    prefix, source, size = ("paired", paired, 200) if use_pairs else ("grpo", pool, 500)
    if (Path(plan[f"{prefix}_manifest"]) != source.FILE or plan[f"{prefix}_samples"] != size
            or Path(config["adapter"]).name != "sft-v3-e2"):
        raise ValueError("训练数据或起始模型不符")
    micro = config["per_device_train_batch_size"]
    accum = config["gradient_accumulation_steps"]
    if (not 1 <= steps <= plan["target_updates"] or micro * accum != k or k < 2
            or config["beta"] != 0 or not 1 <= config["workers"] <= 4):
        raise ValueError("请检查步数、分组、KL 和并发配置")
    return dict(max_steps=steps, seed=study["seeds"]["training"], shuffle_dataset=False,
                num_generations=k, per_device_train_batch_size=micro,
                gradient_accumulation_steps=accum, generation_batch_size=k,
                learning_rate=config["learning_rate"], lr_scheduler_type="constant",
                temperature=plan["temperature"], top_k=0, top_p=1.0, repetition_penalty=1.0,
                max_prompt_length=None, max_completion_length=config["max_completion_length"],
                beta=config["beta"], gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
                fp16=True, bf16=False, optim="adamw_torch", remove_unused_columns=False,
                logging_steps=1, save_steps=plan["checkpoint_interval"], save_only_model=True,
                report_to="none", disable_tqdm=True)


def main():
    """从仓库根目录启动一个分支。短训按步数隔离，拒绝覆盖已有运行。"""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--branch", choices=["single", "multi"])
    modes.add_argument("--study-arm", choices=["scale", "dynamic", "single", "staged"])
    parser.add_argument("--steps", type=int)
    add_temperature(parser, default=None)
    parser.add_argument("--paired", action="store_true", help="使用退款配对 200 题，产物单独保存")
    parser.add_argument("--attempt", type=int, default=1, help="重跑时指定新的正整数编号")
    args = parser.parse_args()
    import torch
    import yaml
    from datasets import Dataset
    from peft import PeftModel
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    check_study()
    config = yaml.safe_load(Path("configs/grpo.yaml").read_text(encoding="utf8"))
    study = yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf8"))
    target = study["training"]["target_updates"]
    dynamic = args.study_arm == "dynamic"
    if args.study_arm:
        if args.steps is not None or args.temperature is not None or args.paired:
            parser.error("--study-arm 使用配置中的固定实验预算")
        source = paired
        args.branch = args.study_arm if args.study_arm in ("single", "staged") else "multi"
        options = study_options(config, study, args.study_arm)
        steps = options["max_steps"]
        output = Path(f"artifacts/d4-k8-{args.study_arm}")
    else:
        steps = target if args.steps is None else args.steps
        options = settings(config, study, steps, args.paired)
        source = paired if args.paired else pool
        output = Path(config["outputs"][args.branch])
        if args.paired:
            output = output.with_name(f"{source.VERSION}-{args.branch}")
        if args.temperature is not None and args.temperature != options["temperature"]:
            options["temperature"] = args.temperature
            output = output.with_name(f"{output.name}-t{args.temperature:.1f}")
        if steps != target:
            output = output.with_name(f"{output.name}-smoke-{steps}")
    if args.attempt < 1:
        parser.error("运行编号必须为正数")
    if args.attempt > 1:
        output = output.with_name(f"{output.name}-run{args.attempt}")
    if output.exists():
        raise FileExistsError(output)
    adapter = Path(config["adapter"])
    info = adapter_identity(adapter)
    if any(info[key] != config[key] for key in ("adapter_sha256", "adapter_config_sha256")):
        raise ValueError("SFT-v3-e2 权重或配置漂移")
    train_args = GRPOConfig(output_dir=str(output), **options)
    if torch.cuda.device_count() != 1 or train_args.world_size != 1:
        raise RuntimeError("仅支持单进程单卡 CUDA")
    tasks = {t["id"]: t for t in source.load_pool()}
    torch.cuda.reset_peak_memory_stats()
    tokenizer, base, env, _ = load_base()
    tokenizer.padding_side = "left"
    # 直接解冻已有 LoRA。再次传入 peft_config 会导致 TRL 合并并重新注入。
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=True, local_files_only=True)
    # TRL 生成结束会重新启用梯度检查点，冻结的嵌入层仍需传递激活梯度。
    model.enable_input_require_grads()
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not params or any("lora_" not in n for n in params):
        raise ValueError("仅允许更新 LoRA 参数")
    before = {n: p.detach().cpu().clone() for n, p in params.items()}
    rows = examples(tasks.values(), tokenizer, options["seed"])
    if dynamic:
        rows = rows[:config["study_v2"]["dynamic_max_groups"]]
    reward, history = make_reward(tasks, rows, args.branch, tokenizer.eos_token_id,
                                  config["workers"], options["num_generations"], output, dynamic)
    output.mkdir(parents=True, exist_ok=False)
    class StepTimer(TrainerCallback):
        """按优化步记录生成、判分和更新的总耗时，跳过的步单独标记。"""

        def on_step_begin(self, args, state, control, **kwargs):
            self.start = perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            history[-1].update(seconds=perf_counter()-self.start,
                               skipped=trainer.accelerator.optimizer_step_was_skipped)

    class DynamicTrainer(GRPOTrainer):
        """单卡每次只提交一整组。丢弃同分组的整批张量，再生成下一题。"""

        def _generate_and_score_completions(self, inputs):
            if not self.model.training:
                return super()._generate_and_score_completions(inputs)
            while len(reward.attempts) < len(rows):
                row = rows[len(reward.attempts)]
                batch = super()._generate_and_score_completions([row.copy() for _ in inputs])
                if reward.attempts[-1]["accepted"]:
                    return batch
                del batch
            raise RuntimeError("动态采样预算用尽，保留原始采样")

    trainer_class = DynamicTrainer if dynamic else GRPOTrainer
    trainer = trainer_class(model=model, args=train_args, processing_class=tokenizer,
                          train_dataset=Dataset.from_list(rows), reward_funcs=reward, callbacks=[StepTimer()])
    if len(model.peft_config) != 1 or trainer.ref_model is not None:
        raise RuntimeError("预期单个 LoRA 且不加载额外参考模型")
    report = dict(branch=args.branch, model=MODEL, revision=REVISION, **info,
                  data_version=source.VERSION, manifest_hash=source.HASH, prompt_version=VERSION,
                  environment=env, packages={k: version(k) for k in ("trl", "peft", "accelerate", "datasets")},
                  options=options, study_arm=args.study_arm,
                  task_ids=[r["task_id"] for r in (rows if dynamic else rows[:steps])])
    (output / "run.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    start = perf_counter()
    result = trainer.train()
    torch.cuda.synchronize()
    if (result.global_step != steps or len(history) != steps or not math.isfinite(result.training_loss)
            or not all(torch.isfinite(p).all() for p in params.values())):
        raise RuntimeError("训练步数异常或发生非有限值")
    changed = any(not torch.equal(before[n], p.detach().cpu()) for n, p in params.items())
    report.update(steps=result.global_step, optimizer_steps=sum(not g["skipped"] for g in history),
                  sampled_groups=len(reward.attempts), generated_tokens=sum(g["tokens"] for g in reward.attempts),
                  task_ids=[g["task_id"] for g in history],
                  weights_changed=changed,
                  mixed_ratio=sum(r["mixed"] for r in history)/steps, groups=history,
                  elapsed_seconds=perf_counter()-start, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  logs=trainer.state.log_history)
    (output / "training.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    if not changed:
        raise RuntimeError("LoRA 未变化，请检查奖励方差和梯度，不能计为有效训练")
    trainer.save_model(str(output))
    print(output, report["mixed_ratio"], report["peak_allocated_bytes"])


if __name__ == "__main__":
    main()
