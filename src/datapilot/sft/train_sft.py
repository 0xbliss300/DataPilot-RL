"""LoRA SFT。默认仅离线预检，只有显式 --train smoke/full 才会加载模型并训练。"""
import argparse
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
from random import Random
from time import perf_counter

from ..benchmark import (MANIFESTS, MODEL, PREVIOUS_TRAIN_MANIFEST, REVISION, SEED,
                         TRAIN_DATA_VERSION, check_study, training_tasks)
from ..model import verify_weights
from ..prompts import VERSION
from .sft_data import encode_example

BASE = Path("artifacts/base")
# 新版 1200 条训练集使用独立输出目录，保留已有 artifacts/sft-v1 基线权重与日志。
OUTPUTS = {"smoke": Path("artifacts/sft-smoke-v2"), "full": Path("artifacts/sft-v2")}


@dataclass(frozen=True)
class Settings:
    """与 configs/sft.yaml 一一对应，未知字段和不兼容的冻结版本均拒绝执行。"""

    model: str
    revision: str
    data_version: str
    prompt_version: str
    seed: int
    target_modules: list[str]
    rank: int
    alpha: int
    dropout: float
    learning_rate: float
    micro_batch: int
    gradient_accumulation: int
    epochs: int
    max_length: int
    smoke_samples: int
    smoke_epochs: int

    def __post_init__(self):
        if (self.model, self.revision, self.data_version, self.prompt_version, self.seed) != (
                MODEL, REVISION, TRAIN_DATA_VERSION, VERSION, SEED):
            raise ValueError("SFT 配置与冻结的基座、题库、提示或种子不一致")
        for n in (self.rank, self.alpha, self.micro_batch, self.gradient_accumulation,
                  self.epochs, self.max_length, self.smoke_epochs, self.smoke_samples):
            if type(n) is not int or n < 1:
                raise ValueError("长度、批量、轮数和 LoRA 参数必须为正整数")
        if not 8 <= self.smoke_samples <= 16:
            raise ValueError("小样本检查限 8 至 16 条")
        if not (0 <= self.dropout < 1 and 0 < self.learning_rate < 1):
            raise ValueError("dropout 或学习率非法")
        if not self.target_modules or len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError("目标层不能为空或重复")
        if not set(self.target_modules) <= {"q_proj", "k_proj", "v_proj", "o_proj"}:
            raise ValueError("仅支持 Qwen 注意力投影层")


def expected_parameters(cfg, layers, shapes):
    """逐层核对注意力矩阵，按 A、B 两个低秩矩阵的形状计算参数总数。"""
    count = 0
    for i in range(layers):
        for module in cfg.target_modules:
            name = f"model.layers.{i}.self_attn.{module}.weight"
            shape = shapes.get(name, ())
            if len(shape) != 2 or cfg.rank > min(shape):
                raise ValueError(f"未命中目标层或秩过大: {name}")
            count += cfg.rank * sum(shape)
    if not count:
        raise ValueError("未找到目标层")
    return count


def select_samples(tasks, cfg, mode):
    """小样本分模板抽取，完整训练保留冻结清单中重复示范的原始权重。"""
    if not tasks or any(t["split"] != "train" or t["kind"] != "sql" for t in tasks):
        raise ValueError("仅可使用训练集 SQL 题")
    if mode == "full":
        return tasks
    if mode != "smoke":
        raise ValueError("未知训练模式")
    families = {}
    for task in tasks:
        families.setdefault(task["template"], []).append(task)
    rng = Random(cfg.seed)
    return [rng.choice(families[k]) for k in rng.sample(sorted(families), cfg.smoke_samples)]


def pad_batch(examples, pad_id):
    """右填充到批内最大长度。提示参与注意力，填充和提示均不参与损失。"""
    if pad_id is None or not examples:
        raise ValueError("缺少填充标记或样本")
    width = max(len(e["input_ids"]) for e in examples)
    fill = {"input_ids": pad_id, "attention_mask": 0, "labels": -100}
    return {key: [e[key] + [value] * (width - len(e[key])) for e in examples]
            for key, value in fill.items()}


def prepare(tasks, tokenizer, cfg):
    """逐题核对 SQL 和 EOS，拒绝静默截断，返回样本与 token 长度统计。"""
    samples = [encode_example(t, tokenizer) for t in tasks]
    lengths = [len(s["input_ids"]) for s in samples]
    over = sum(n > cfg.max_length for n in lengths)
    if over:
        raise ValueError(f"{over}/{len(tasks)} 条超长，最长 {max(lengths)}，请调整 max_length")
    summary = dict(samples=len(tasks), max_tokens=max(lengths), truncation_rate=0.0,
                   supervised_tokens=sum(v != -100 for s in samples for v in s["labels"]))
    return samples, summary


def trainer_options(cfg, mode, output):
    """返回 TRL 参数。已有预编码标签，禁止再次套模板、分词或自动截断。"""
    return dict(output_dir=str(output), seed=cfg.seed, data_seed=cfg.seed,
                num_train_epochs=cfg.smoke_epochs if mode == "smoke" else cfg.epochs,
                per_device_train_batch_size=cfg.micro_batch,
                gradient_accumulation_steps=cfg.gradient_accumulation,
                learning_rate=cfg.learning_rate, lr_scheduler_type="constant",
                optim="adamw_torch", bf16=True, fp16=False, max_grad_norm=1.0,
                gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                dataset_kwargs={"skip_prepare_dataset": True}, max_length=cfg.max_length,
                packing=False, remove_unused_columns=False, logging_steps=1,
                logging_nan_inf_filter=False, report_to="none", save_strategy="no",
                eval_strategy="no", dataloader_num_workers=0)


def train(cfg, mode, tokenizer, samples, summary, expected, epoch_run=None):
    """显式训练入口。只保存验证过更新的适配器、分词器、配置与训练记录。"""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType
    from transformers import AutoModelForCausalLM, set_seed
    from trl import SFTConfig, SFTTrainer

    output = epoch_run or OUTPUTS[mode]
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有实验: {output}")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("请指定一张支持 BF16 的 CUDA 显卡")
    options = trainer_options(cfg, mode, output)
    args = SFTConfig(**options)
    set_seed(cfg.seed)
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(BASE, local_files_only=True, dtype=torch.bfloat16)
    model.config.use_cache = False
    lora = LoraConfig(task_type=TaskType.CAUSAL_LM, r=cfg.rank, lora_alpha=cfg.alpha,
                      target_modules=cfg.target_modules, lora_dropout=cfg.dropout, bias="none")

    def collate(examples):
        batch = pad_batch(examples, tokenizer.pad_token_id)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}

    # 由 TRL 注入一次适配器。独占新目录，保留中断实验供排查。
    output.mkdir(exist_ok=False)
    trainer = SFTTrainer(model=model, args=args, peft_config=lora, processing_class=tokenizer,
                         train_dataset=Dataset.from_list(samples), data_collator=collate)
    adapter = trainer.model
    params = {n: p for n, p in adapter.named_parameters() if p.requires_grad}
    if (sum(p.numel() for p in params.values()) != expected or
            any(".lora_A." not in n and ".lora_B." not in n for n in params)):
        raise RuntimeError("可训练参数与 LoRA 目标不符")
    adapter.print_trainable_parameters()
    before = {n: p.detach().cpu().clone() for n, p in params.items()}
    start = perf_counter()
    if epoch_run:
        from transformers import TrainerCallback

        class SaveEpoch(TrainerCallback):
            """在完整轮次结束时保存独立适配器，不改变优化器和采样状态。"""

            def on_epoch_end(self, args, state, control, **kwargs):
                epoch = round(state.epoch)
                if not math.isclose(epoch, state.epoch):
                    raise RuntimeError("未完成整个训练轮次")
                target = epoch_path(output, epoch)
                target.mkdir()
                adapter.save_pretrained(target, safe_serialization=True, save_embedding_layers=False)
                tokenizer.save_pretrained(target)
                print(f"已保存 {target}，更新 {state.global_step} 步", flush=True)

        trainer.add_callback(SaveEpoch())
    result = trainer.train()
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    history = trainer.state.log_history
    norms = [row["grad_norm"] for row in history if "grad_norm" in row]
    if not norms or not all(math.isfinite(v) for v in norms) or max(norms) <= 0:
        raise RuntimeError("未观察到有效非零梯度")
    if not math.isfinite(result.training_loss) or not all(torch.isfinite(p).all() for p in params.values()):
        raise RuntimeError("训练结果含非有限值")
    if not any(not torch.equal(before[n], p.detach().cpu()) for n, p in params.items()):
        raise RuntimeError("适配器未更新")
    metadata = dict(**summary, mode=mode, config=asdict(cfg), options=options,
                    train_data_version=TRAIN_DATA_VERSION,
                    train_manifest=MANIFESTS["train"],
                    previous_train_manifest=PREVIOUS_TRAIN_MANIFEST,
                    trainable_parameters=expected,
                    steps=result.global_step, loss=result.training_loss, history=history,
                    elapsed_seconds=elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    gpu=torch.cuda.get_device_name(), python=platform.python_version(),
                    packages={k: version(k) for k in ("torch", "transformers", "peft", "trl",
                                                       "accelerate", "datasets", "safetensors")})
    if not epoch_run:
        adapter.save_pretrained(output, safe_serialization=True, save_embedding_layers=False)
        tokenizer.save_pretrained(output)
    (output / "training.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def epoch_path(run, epoch):
    """以实验名和轮次区分逐题预测与报告。"""
    return run / f"{run.name}-e{epoch}"


def parse_args(argv=None):
    """默认预检，禁止缩写参数意外开启训练。"""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=Path("configs/sft.yaml"))
    parser.add_argument("--train", choices=tuple(OUTPUTS), help="显式启动小样本或全量训练")
    parser.add_argument("--epoch-run", type=Path, help="全量训练逐轮保存目录，训练后逐轮评测")
    args = parser.parse_args(argv)
    if args.epoch_run and args.train != "full":
        parser.error("--epoch-run 仅用于 --train full")
    return args


def main(argv=None):
    """默认只检查配置、分词、权重摘要和文件头，不构造模型、优化器或训练器。"""
    args = parse_args(argv)
    import yaml
    from safetensors import safe_open
    from transformers import AutoTokenizer

    cfg = Settings(**yaml.safe_load(args.config.read_text(encoding="utf8")))
    check_study()
    verify_weights(BASE)
    spec = json.loads((BASE / "config.json").read_text(encoding="utf8"))
    if cfg.max_length > spec["max_position_embeddings"]:
        raise ValueError("配置长度超过基座上下文限制")
    with safe_open(BASE / "model.safetensors", framework="numpy") as weights:
        shapes = {name: weights.get_slice(name).get_shape() for name in weights.keys()}
    expected = expected_parameters(cfg, spec["num_hidden_layers"], shapes)
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    tasks = select_samples(training_tasks(), cfg, args.train or "full")
    samples, summary = prepare(tasks, tokenizer, cfg)
    pad_batch(samples[:2], tokenizer.pad_token_id)
    summary["task_ids"] = [t["id"] for t in tasks]
    print(f"样本 {len(tasks)}，最长 {summary['max_tokens']} tokens，截断 0，预计 LoRA 参数 {expected}")
    print("首条监督区间", tokenizer.decode([v for v in samples[0]["labels"] if v != -100]))
    if args.train is None:
        print("仅预检，未加载模型或启动训练。")
        return
    train(cfg, args.train, tokenizer, samples, summary, expected, args.epoch_run)
    if args.epoch_run:
        import gc
        import torch
        from .eval_epochs import evaluate_run

        # 释放训练模型后依次加载各轮权重，避免同时驻留两个基座。
        gc.collect()
        torch.cuda.empty_cache()
        evaluate_run(args.epoch_run)


if __name__ == "__main__":
    main()
