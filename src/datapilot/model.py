"""Generate once per dev SQL question, without access to answer fields in messages."""
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from .prompts import prompt, VERSION
from time import perf_counter
import hashlib

REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"


def main():
    path = Path("artifacts/base")
    with (path / "model.safetensors").open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != (
                "c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8"):
            raise ValueError("Unexpected weights for " + REVISION)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float16).to("cuda").eval()
    tasks = [json.loads(line) for line in Path("data/manifests/dev.jsonl").read_text(
        encoding="utf8").splitlines()]
    with Path("artifacts/base-outputs.jsonl").open("x", encoding="utf8") as out:
        for task in tasks:
            if task["kind"] != "sql":
                continue
            messages = [{"role":"user", "content":prompt(task["question"])}]
            inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                    return_tensors="pt", return_dict=True).to("cuda")
            start = perf_counter()
            with torch.inference_mode():
                result = model.generate(**inputs, max_new_tokens=256, do_sample=False)
            tokens = result[0, inputs.input_ids.shape[1]:]
            text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            row = dict(id=task["id"], model="Qwen/Qwen2.5-Coder-1.5B-Instruct",
                       revision=REVISION, prompt_version=VERSION, input_tokens=inputs.input_ids.shape[1],
                       elapsed_ms=round((perf_counter()-start)*1000, 2),
                       tokens=len(tokens), complete=int(tokens[-1]) in model.generation_config.eos_token_id,
                       raw=text)
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            print(task["id"], len(tokens), flush=True)


if __name__ == "__main__":
    main()
