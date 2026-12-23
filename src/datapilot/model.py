"""在本地 CUDA 上生成冻结开发集的 Base 预测，支持显式断点续跑。"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

from .benchmark import (MAX_NEW_TOKENS, PREDICTIONS, REVISION, SEED,
                        check_predictions, check_study, identity, sql_tasks)
from .prompts import prompt


def check_adapter(row, info):
    """以权重和配置摘要校验预测来源，禁止混用 Base 和不同 LoRA。"""
    if any(row.get(k) != (info or {}).get(k)
           for k in ("adapter", "adapter_sha256", "adapter_config_sha256")):
        raise ValueError("预测的适配器或配置与当前模型不一致")


def resume_index(path, tasks, resume, adapter_info=None):
    """返回下一题的索引。禁止覆盖旧记录或向残缺 JSONL 追加。"""
    if not path.exists():
        return 0
    if not resume:
        raise FileExistsError(f"{path} 已存在，继续生成请使用 --resume")
    content = path.read_bytes()
    rows = [json.loads(line) for line in content.splitlines()]
    check_predictions(tasks, rows, partial=True)
    for row in rows:
        check_adapter(row, adapter_info)
    if rows and not content.endswith(b"\n"):
        raise ValueError("预测文件末尾缺少换行，请先检查最后一条记录")
    return len(rows)


def verify_weights(path):
    """检查本地权重与冻结基座一致，摘要不符时拒绝加载。"""
    with (path / "model.safetensors").open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != (
                "c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8"):
            raise ValueError("Unexpected weights for " + REVISION)


def load_base():
    """校验并加载本地 FP16 基座，返回分词器、模型、运行环境和结束标记。"""
    import torch
    import transformers

    path = Path("artifacts/base")
    verify_weights(path)
    torch.manual_seed(SEED)
    tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float16).to("cuda").eval()
    env = dict(python=platform.python_version(), torch=torch.__version__,
               transformers=transformers.__version__, gpu=torch.cuda.get_device_name(), dtype="fp16")
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos)
    return tokenizer, model, env, stop_ids


def main():
    """从仓库根目录执行。每题只生成一次，耗时按毫秒记录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="核对已有记录后从下一题继续")
    args = parser.parse_args()
    check_study()
    generate_dev(sql_tasks("dev"), PREDICTIONS, args.resume)


def adapter_identity(adapter):
    """读取 LoRA 权重与配置摘要，Base 返回空字典。"""
    info = {}
    if adapter is not None:
        info = dict(adapter=adapter.name,
                    adapter_sha256=hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
                    adapter_config_sha256=hashlib.sha256((adapter / "adapter_config.json").read_bytes()).hexdigest())
    return info


def load_inference(adapter=None):
    """共享开发集推理和训练候选采样的模型加载方式。"""
    tokenizer, model, env, stop_ids = load_base()
    if adapter is not None:
        import peft
        model = peft.PeftModel.from_pretrained(model, str(adapter), local_files_only=True).eval()
        env["peft"] = peft.__version__
    return tokenizer, model, env, stop_ids


def generate_dev(tasks, path, resume, adapter=None):
    """共用 Base 的逐题生成流程，续跑前校验 LoRA 权重和配置。"""
    info = adapter_identity(adapter)
    start_at = resume_index(path, tasks, resume, info)
    if start_at == len(tasks):
        print(f"已有完整预测，共 {start_at} 题")
        return

    import torch
    tokenizer, model, env, stop_ids = load_inference(adapter)
    mode = "a" if resume and path.exists() else "x"
    with path.open(mode, encoding="utf8") as out:
        for task in tasks[start_at:]:
            # 只将业务问题送进提示构造器，标准 SQL 和快照摘要保留在离线侧。
            messages = [{"role": "user", "content": prompt(task["question"])}]
            inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                    return_tensors="pt", return_dict=True).to("cuda")
            start = perf_counter()
            with torch.inference_mode():
                result = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            tokens = result[0, inputs.input_ids.shape[1]:]
            text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            row = dict(**identity(task), **info, environment=env, input_tokens=inputs.input_ids.shape[1],
                       elapsed_ms=round((perf_counter()-start)*1000, 2),
                       tokens=len(tokens), complete=int(tokens[-1]) in stop_ids, raw=text)
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            print(task["id"], len(tokens), flush=True)


if __name__ == "__main__":
    main()
