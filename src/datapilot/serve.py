"""从 RL 根目录运行 python -m datapilot.serve，单进程独占本地基座或 LoRA。"""
import argparse
from contextlib import asynccontextmanager
import json
from pathlib import Path
import subprocess
from threading import Lock
from time import perf_counter, time
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .benchmark import DATA_VERSION, MAX_NEW_TOKENS, MODEL, REVISION
from .model import adapter_identity, load_inference
from .prompts import VERSION as PROMPT_VERSION

ADAPTER = Path("artifacts/sft-v3/sft-v3-e2")
BASE_SHA256 = "c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8"


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=4096)


class Completion(BaseModel):
    """仅接受非流式贪心生成，防止静默忽略采样配置。"""
    model_config = ConfigDict(extra="forbid")
    model: str
    messages: list[Message] = Field(min_length=1, max_length=8)
    temperature: float = Field(default=0, ge=0, le=0)
    max_tokens: int = Field(default=256, ge=1, le=256)
    stream: Literal[False] = False


def resolve_model(adapter_arg):
    """解析启动参数：'base' 或 None 表示裸基座，否则要求存在适配器目录。"""
    if adapter_arg is None or str(adapter_arg).lower() in ("base", "none"):
        return None, "base"
    path = Path(adapter_arg)
    if not (path / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"适配器权重不存在: {path}")
    return path, path.name


def git_commit():
    """读取当前仓库 HEAD 摘要，无法读取时返回 unknown。"""
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "unknown"


def build_manifest(adapter=ADAPTER, model_name=None):
    """生成模型版本清单，绑定基座、适配器、提示、数据与代码版本。"""
    info = adapter_identity(adapter)
    name = model_name or (adapter.name if adapter is not None else "base")
    return dict(
        model_version=name,
        base_model=MODEL,
        base_revision=REVISION,
        base_weights_sha256=BASE_SHA256,
        adapter_path=str(adapter.as_posix()) if adapter is not None else None,
        adapter_sha256=info.get("adapter_sha256"),
        adapter_config_sha256=info.get("adapter_config_sha256"),
        prompt_version=PROMPT_VERSION,
        data_version=DATA_VERSION,
        decoding="greedy",
        max_new_tokens=MAX_NEW_TOKENS,
        code_commit=git_commit(),
    )


def load_generator(adapter=ADAPTER):
    """复用开发集加载器和聊天模板，返回生成函数。"""
    import torch

    tokenizer, model, _, stops = load_inference(adapter)

    @torch.inference_mode()
    def generate(messages, limit):
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                return_tensors="pt", return_dict=True)
        size = inputs.input_ids.shape[1]
        if size > 2048:
            raise HTTPException(400, "输入超过 2048 tokens")
        output = model.generate(**inputs.to("cuda"), max_new_tokens=limit, do_sample=False)
        tokens = output[0, size:]
        reason = "stop" if int(tokens[-1]) in stops else "length"
        return tokenizer.decode(tokens, skip_special_tokens=True).strip(), reason, size, len(tokens)

    return generate


def create_app(loader=None, model_name=None, adapter=ADAPTER):
    """启动完成后才接收请求。测试可注入无需 CUDA 的生成器。"""
    name = model_name or (adapter.name if adapter is not None else "base")
    factory = loader or (lambda: load_generator(adapter))
    lock = Lock()

    @asynccontextmanager
    async def lifespan(app):
        app.state.generate = factory()
        yield
        del app.state.generate

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "model": name}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": name, "object": "model",
                                            "created": 0, "owned_by": "local"}]}

    @app.post("/v1/chat/completions")
    def complete(body: Completion):
        if body.model != name:
            raise HTTPException(404, "模型未加载")
        # 单卡串行，避免并发分配多份生成缓存。
        with lock:
            text, reason, n, m = app.state.generate(
                [item.model_dump() for item in body.messages], body.max_tokens)
        return dict(id="chatcmpl-" + uuid4().hex, object="chat.completion",
                    created=int(time()), model=body.model,
                    choices=[dict(index=0, finish_reason=reason,
                                  message=dict(role="assistant", content=text))],
                    usage=dict(prompt_tokens=n, completion_tokens=m, total_tokens=n + m))

    return app


def run_parity(adapter, reference_jsonl, output_path, count=5):
    """用真实 HTTP 路由复测前 count 题开发集，与离线预测逐题比对并写入报告。"""
    from fastapi.testclient import TestClient

    from .benchmark import read, sql_tasks
    from .evaluate import score
    from .prompts import prompt

    tasks = sql_tasks("dev")[:count]
    refs = read(reference_jsonl)[:count]
    model_name = adapter.name if adapter is not None else "base"
    rows = []
    with TestClient(create_app(adapter=adapter, model_name=model_name)) as client:
        for task, ref in zip(tasks, refs, strict=True):
            if task["id"] != ref["id"]:
                raise ValueError(f"离线参考题号不匹配: {task['id']} vs {ref['id']}")
            messages = [{"role": "user", "content": prompt(task["question"])}]
            start = perf_counter()
            res = client.post("/v1/chat/completions", json=dict(
                model=model_name, messages=messages, temperature=0, max_tokens=MAX_NEW_TOKENS, stream=False))
            elapsed_ms = round((perf_counter() - start) * 1000, 2)
            if res.status_code != 200:
                raise RuntimeError(f"HTTP 推理失败 ({res.status_code}): {res.text}")
            payload = res.json()
            choice = payload["choices"][0]
            raw = choice["message"]["content"]
            complete = choice["finish_reason"] == "stop"
            scored = score(task, dict(ref, raw=raw, complete=complete))
            ref_scored = score(task, ref)
            rows.append(dict(
                id=task["id"],
                model_version=model_name,
                prompt_tokens=payload["usage"]["prompt_tokens"],
                completion_tokens=payload["usage"]["completion_tokens"],
                finish_reason=choice["finish_reason"],
                elapsed_ms=elapsed_ms,
                text_match=raw == ref["raw"],
                complete_match=complete == ref["complete"],
                ex_match=scored["ex"] == ref_scored["ex"],
                serve_ex=scored["ex"],
                offline_ex=ref_scored["ex"],
                serve_raw=raw,
                offline_raw=ref["raw"],
            ))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf8") as out:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=out)
    return rows


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--adapter", default=str(ADAPTER),
                        help="LoRA 适配器路径，传 base 加载裸基座")
    parser.add_argument("--write-manifest", type=Path,
                        help="将当前模型版本清单写入指定 JSON 后退出")
    parser.add_argument("--parity", type=Path,
                        help="与指定离线预测 JSONL 对比前 5 题，结果写入 reports/serving-parity.jsonl")
    args = parser.parse_args()
    adapter_path, name = resolve_model(args.adapter)
    if args.write_manifest:
        manifest = build_manifest(adapter_path, name)
        args.write_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.write_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        print(f"已写入清单: {args.write_manifest} ({name})")
    elif args.parity:
        rows = run_parity(adapter_path, args.parity, Path("reports/serving-parity.jsonl"))
        matched = sum(r["text_match"] and r["ex_match"] for r in rows)
        avg_ms = round(sum(r["elapsed_ms"] for r in rows) / len(rows), 2)
        print(f"Parity {matched}/{len(rows)} 完全一致，平均单题耗时 {avg_ms} ms")
    else:
        uvicorn.run(create_app(adapter=adapter_path, model_name=name), host="127.0.0.1", port=args.port)
