"""按 configs/eval.yaml 冻结配置执行独立测试集与挑战集离线评测与统计分析。"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

from .benchmark import (DATA_VERSION, MANIFESTS, MAX_NEW_TOKENS, SEED,
                        check_split_predictions, check_study, read,
                        split_identity, sql_tasks)
from .evaluate import score
from .model import adapter_identity, check_adapter, load_inference
from .prompts import VERSION as PROMPT_VERSION, prompt


def load_eval_config(path=Path("configs/eval.yaml")):
    """读取评测配置并校验与冻结版本一致。"""
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf8"))
    if cfg["data_version"] != DATA_VERSION:
        raise ValueError(f"数据版本不一致: {cfg['data_version']} != {DATA_VERSION}")
    if cfg["decoding"] != "greedy" or cfg["max_new_tokens"] != MAX_NEW_TOKENS or cfg["seed"] != SEED:
        raise ValueError("评测解码配置与冻结参数不一致")
    return cfg


def git_status_info():
    """记录代码 commit 与工作区是否脏，供 run_manifest 溯源。"""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
        return dict(commit=commit, dirty=dirty)
    except Exception:
        return dict(commit="unknown", dirty=None)


def trim_tokens(tokens, stops):
    """截断到首个结束标记（含），去除左填充批次末尾多余 token。"""
    for i, tok in enumerate(tokens):
        if tok in stops:
            return tokens[: i + 1], True
    return tokens, False


def predict_split(tasks, split, tokenizer, model, env, stops, info, batch_size):
    """按固定批次贪心生成指定切分 SQL 预测，不接触任何标准答案或快照。"""
    import torch

    for offset in range(0, len(tasks), batch_size):
        batch = tasks[offset : offset + batch_size]
        messages = [[{"role": "user", "content": prompt(t["question"])}] for t in batch]
        inputs = tokenizer.apply_chat_template(
            messages, padding=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True,
        ).to("cuda")
        width = inputs.input_ids.size(1)
        start = perf_counter()
        with torch.inference_mode():
            outputs = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
        batch_ms = (perf_counter() - start) * 1000
        per_item_ms = round(batch_ms / len(batch), 2)
        for task, row in zip(batch, outputs[:, width:].tolist(), strict=True):
            tokens, complete = trim_tokens(row, stops)
            yield dict(
                **split_identity(task, split),
                **info,
                split=split,
                environment=env,
                batch_size=batch_size,
                elapsed_ms=per_item_ms,
                complete=complete,
                tokens=len(tokens),
                raw=tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            )


def run_eval(cfg, resume=False):
    """冻结 run_manifest，按模型顺序生成并评分所有切分，保留原始预测。"""
    check_study()
    raw_dir = Path(cfg["raw_dir"])
    report_dir = Path(cfg["report_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # 写入运行清单（支持断点续跑时不覆盖已有清单，改做一致性校验）
    model_records = []
    for m in cfg["models"]:
        adapter = Path(m["adapter"]) if m.get("adapter") else None
        info = adapter_identity(adapter)
        model_records.append(dict(id=m["id"], name=m["name"], role=m["role"],
                                  adapter_path=m.get("adapter"), **info))

    run_manifest = dict(
        version=cfg["version"],
        data_version=cfg["data_version"],
        prompt_version=PROMPT_VERSION,
        splits={s: dict(count=len(sql_tasks(s)), manifest_hash=MANIFESTS[s]) for s in cfg["splits"]},
        decoding=cfg["decoding"],
        max_new_tokens=cfg["max_new_tokens"],
        batch_size=cfg["batch_size"],
        seed=cfg["seed"],
        git=git_status_info(),
        models=model_records,
    )
    manifest_path = report_dir / "run_manifest.json"
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    # 逐模型独立加载基座 + 适配器，保证无跨适配器残留污染。
    tasks_by_split = {s: sql_tasks(s) for s in cfg["splits"]}
    cache = {}
    for entry in model_records:
        adapter = Path(entry["adapter_path"]) if entry["adapter_path"] else None
        info = adapter_identity(adapter)
        need_gen = [
            s for s in cfg["splits"]
            if not (raw_dir / f"{s}-{entry['name']}.jsonl").exists()
        ]
        if need_gen:
            tokenizer, model, env, stops = load_inference(adapter)
            tokenizer.padding_side = "left"
            for split in need_gen:
                raw_path = raw_dir / f"{split}-{entry['name']}.jsonl"
                t0 = perf_counter()
                rows = list(predict_split(
                    tasks_by_split[split], split, tokenizer, model, env, stops, info, cfg["batch_size"],
                ))
                with raw_path.open("x", encoding="utf8") as out:
                    for r in rows:
                        print(json.dumps(r, ensure_ascii=False), file=out)
                print(f"[GEN] {entry['id']}:{entry['name']} {split} ({len(rows)} 题) 用时 {perf_counter()-t0:.1f}s",
                      flush=True)
            del model, tokenizer
            import torch
            torch.cuda.empty_cache()

        for split in cfg["splits"]:
            raw_path = raw_dir / f"{split}-{entry['name']}.jsonl"
            report_path = report_dir / f"{split}-{entry['name']}.jsonl"
            rows = read(raw_path)
            tasks = tasks_by_split[split]
            check_split_predictions(tasks, rows, split)
            for r in rows:
                check_adapter(r, info)

            if report_path.exists() and resume:
                scored = read(report_path)
                if len(scored) == len(tasks):
                    print(f"[SKIP] 复用已有评分: {report_path}", flush=True)
                    continue

            t0 = perf_counter()
            def eval_one(task, row):
                key = (task["id"], row["raw"], row["complete"])
                if key not in cache:
                    res = score(task, row)
                    cache[key] = {k: res[k] for k in ("template", "sql", "parse_status", "snapshots", "ex")}
                return {**row, **cache[key]}

            with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
                scored = list(pool.map(eval_one, tasks, rows))
            with report_path.open("w", encoding="utf8") as out:
                for r in scored:
                    print(json.dumps(r, ensure_ascii=False), file=out)
            ex = sum(r["ex"] for r in scored)
            print(f"[SCORE] {entry['id']}:{entry['name']} {split} EX {ex}/{len(scored)} ({ex/len(scored):.2%}) "
                  f"用时 {perf_counter()-t0:.1f}s", flush=True)


def cluster_bootstrap_diff(rows_a, rows_b, *, repetitions=2000, confidence=0.95, seed=42):
    """按模板族整群有放回重采样，估计 EX(A) - EX(B) 的置信区间（单位：比例差）。"""
    if len(rows_a) != len(rows_b) or not rows_a:
        raise ValueError("配对评测样本数量不一致或为空")
    by_family = defaultdict(list)
    for ra, rb in zip(rows_a, rows_b, strict=True):
        if ra["id"] != rb["id"] or ra["template"] != rb["template"]:
            raise ValueError(f"配对题号或模板族不一致: {ra['id']} vs {rb['id']}")
        by_family[ra["template"]].append(ra["ex"] - rb["ex"])

    families = sorted(by_family)
    point = sum(ra["ex"] - rb["ex"] for ra, rb in zip(rows_a, rows_b, strict=True)) / len(rows_a)
    rng = random.Random(seed)
    samples = []
    for _ in range(repetitions):
        picked = rng.choices(families, k=len(families))
        total_diff = 0
        total_n = 0
        for fam in picked:
            diffs = by_family[fam]
            total_diff += sum(diffs)
            total_n += len(diffs)
        samples.append(total_diff / total_n)
    samples.sort()
    alpha = (1.0 - confidence) / 2.0
    lo = samples[int(alpha * repetitions)]
    hi = samples[min(repetitions - 1, int((1.0 - alpha) * repetitions))]
    wins_a = [ra["id"] for ra, rb in zip(rows_a, rows_b, strict=True) if ra["ex"] > rb["ex"]]
    wins_b = [ra["id"] for ra, rb in zip(rows_a, rows_b, strict=True) if rb["ex"] > ra["ex"]]
    text_changed = sum(ra["raw"] != rb["raw"] for ra, rb in zip(rows_a, rows_b, strict=True))
    return dict(
        n=len(rows_a),
        families=len(families),
        diff=round(point, 6),
        ci_low=round(lo, 6),
        ci_high=round(hi, 6),
        a_only_count=len(wins_a),
        b_only_count=len(wins_b),
        text_changed=text_changed,
        a_only_ids=wins_a,
        b_only_ids=wins_b,
    )


def summarize_model(rows):
    """汇总单模型在所有快照与单快照上的正确率、误判率及错误原因分布。"""
    n = len(rows)
    ex = sum(r["ex"] for r in rows)
    simple_ok = sum(1 for r in rows if r["snapshots"]["simple"]["matched"])
    split_ok = sum(1 for r in rows if r["snapshots"]["split"]["matched"])
    held_ok = sum(1 for r in rows if "held" in r["snapshots"] and r["snapshots"]["held"]["matched"])
    false_pos = sum(1 for r in rows if r["snapshots"]["simple"]["matched"] and not r["ex"])
    truncated = sum(1 for r in rows if not r["complete"])
    reasons = Counter()
    for r in rows:
        if not r["ex"]:
            for v in ("simple", "split", "held"):
                if v in r["snapshots"] and not r["snapshots"][v]["matched"]:
                    reasons[f"{v}:{r['snapshots'][v]['reason']}"] += 1
                    break
    by_tpl = defaultdict(lambda: [0, 0])
    for r in rows:
        by_tpl[r["template"]][0] += r["ex"]
        by_tpl[r["template"]][1] += 1
    avg_ms = round(sum(r.get("elapsed_ms", 0.0) for r in rows) / n, 2) if n else 0.0
    avg_tok = round(sum(r.get("tokens", 0) for r in rows) / n, 2) if n else 0.0
    return dict(
        n=n, ex=ex, ex_rate=round(ex / n, 6),
        simple_ok=simple_ok, split_ok=split_ok, held_ok=held_ok,
        false_pos=false_pos, truncated=truncated,
        avg_ms=avg_ms, avg_tokens=avg_tok,
        failure_reasons=dict(reasons.most_common()),
        by_template={k: dict(correct=v[0], total=v[1]) for k, v in sorted(by_tpl.items())},
    )


def analyze(cfg):
    """纯 CPU 汇总评测结果，生成 summary.csv、bootstrap.json 与 report.md。"""
    report_dir = Path(cfg["report_dir"])
    boot = cfg["bootstrap"]
    models = cfg["models"]
    all_rows = {}
    summaries = {}
    csv_rows = []
    pair_results = {}

    for split in cfg["splits"]:
        all_rows[split] = {}
        summaries[split] = {}
        for m in models:
            path = report_dir / f"{split}-{m['name']}.jsonl"
            rows = read(path)
            all_rows[split][m["id"]] = rows
            s = summarize_model(rows)
            summaries[split][m["id"]] = s
            csv_rows.append(dict(
                split=split, model_id=m["id"], model_name=m["name"],
                n=s["n"], ex=s["ex"], ex_pct=f"{s['ex_rate']*100:.2f}%",
                simple_ok=s["simple_ok"], split_ok=s["split_ok"], held_ok=s["held_ok"],
                simple_false_pos=s["false_pos"], truncated=s["truncated"],
                avg_ms=s["avg_ms"], avg_tokens=s["avg_tokens"],
            ))

        # 计算核心配对差值：C-B, C-G, G-B
        ids = {m["id"]: m["name"] for m in models}
        pair_results[split] = {}
        for left, right in [("C", "B"), ("C", "G"), ("G", "B")]:
            if left in all_rows[split] and right in all_rows[split]:
                pair_results[split][f"{left}_minus_{right}"] = dict(
                    left=f"{left}({ids[left]})",
                    right=f"{right}({ids[right]})",
                    **cluster_bootstrap_diff(
                        all_rows[split][left], all_rows[split][right],
                        repetitions=boot["repetitions"],
                        confidence=boot["confidence"],
                        seed=boot["seed"],
                    ),
                )

    # 写 summary.csv
    csv_path = report_dir / "summary.csv"
    with csv_path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # 写 bootstrap.json
    boot_path = report_dir / "bootstrap.json"
    boot_payload = dict(bootstrap=boot, summaries=summaries, pairs=pair_results)
    boot_path.write_text(json.dumps(boot_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    # 生成 Markdown 总结报告
    md = [f"# {cfg['version']} 独立测试集与挑战集正式评测报告\n"]
    md.append(f"数据版本 `{cfg['data_version']}`，提示 `{PROMPT_VERSION}`，贪心解码 `max_new_tokens={cfg['max_new_tokens']}`，"
              f"三快照严格判分（`simple` + `split` + `held` 全通过记 1 分）。运行配置与权重摘要见 [run_manifest.json](run_manifest.json)。\n")

    md.append("## 一、总览结果\n")
    md.append("| 切分 | 组别 | 模型 | 题数 | 三快照 EX | 仅 simple | 仅 split | 仅 held | simple 误判数 | 截断 | 平均耗时(ms) |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in csv_rows:
        md.append(f"| {r['split']} | {r['model_id']} | `{r['model_name']}` | {r['n']} | **{r['ex']}/{r['n']} ({r['ex_pct']})** | "
                  f"{r['simple_ok']} | {r['split_ok']} | {r['held_ok']} | {r['simple_false_pos']} | {r['truncated']} | {r['avg_ms']} |")

    md.append("\n## 二、配对差异与 2000 次模板族 Bootstrap 95% 置信区间\n")
    md.append("| 切分 | 对照 | 点估计（百分点） | 95% CI（百分点） | 前者独对 | 后者独对 | 文本变化题数 |")
    md.append("|---|---|---:|---|---:|---:|---:|")
    for split in cfg["splits"]:
        for key, p in pair_results[split].items():
            md.append(f"| {split} | {p['left']} − {p['right']} | {p['diff']*100:+.2f} pp | "
                      f"[{p['ci_low']*100:+.2f}, {p['ci_high']*100:+.2f}] pp | "
                      f"{p['a_only_count']} | {p['b_only_count']} | {p['text_changed']} |")

    md.append("\n## 三、按模板族拆分（三快照 EX）\n")
    for split in cfg["splits"]:
        md.append(f"### {split}\n")
        header = "| 模板族 | 题数 | " + " | ".join(f"{m['id']}: `{m['name']}`" for m in models) + " |"
        sep = "|---|---:|" + "---:|" * len(models)
        md.append(header)
        md.append(sep)
        templates = sorted(summaries[split][models[0]["id"]]["by_template"].keys())
        for tpl in templates:
            total = summaries[split][models[0]["id"]]["by_template"][tpl]["total"]
            cells = [f"{summaries[split][m['id']]['by_template'][tpl]['correct']}/{total}" for m in models]
            md.append(f"| `{tpl}` | {total} | " + " | ".join(cells) + " |")
        md.append("")

    md.append("## 四、失败原因与代表性差异样例\n")
    for split in cfg["splits"]:
        md.append(f"### {split} 错误诊断\n")
        for m in models:
            s = summaries[split][m["id"]]
            md.append(f"- **{m['id']} (`{m['name']}`)**：错 {s['n']-s['ex']} 题；首个失败原因分布 `{s['failure_reasons']}`")
        # 展示 C vs B 和 C vs G 的独有胜负题号（如有）
        for key in ("C_minus_B", "C_minus_G"):
            if key in pair_results[split]:
                p = pair_results[split][key]
                if p["a_only_ids"] or p["b_only_ids"]:
                    md.append(f"- **{p['left']} vs {p['right']}**：前者独对 `{p['a_only_ids'][:10]}`，后者独对 `{p['b_only_ids'][:10]}`")
        # 展示多快照 C 在该切分上的最多 3 条代表性错题（按模板去重）
        c_rows = all_rows[split].get("C") or all_rows[split][models[-1]["id"]]
        seen_tpl = set()
        examples = []
        for r in c_rows:
            if not r["ex"] and r["template"] not in seen_tpl:
                seen_tpl.add(r["template"])
                examples.append(r)
                if len(examples) >= 3:
                    break
        if examples:
            md.append("\n代表性错题（按模板抽样，取 C 模型输出）：\n")
            for ex in examples:
                snap_str = ", ".join(f"{k}={v['reason']}" for k, v in ex["snapshots"].items())
                md.append(f"- `{ex['id']}`（`{ex['template']}`，{snap_str}）：`{ex['sql'].replace(chr(10), ' ')}`")
        md.append("")

    report_md = report_dir / "report.md"
    report_md.write_text("\n".join(md) + "\n", encoding="utf8")
    print(f"已输出汇总: {csv_path}, {boot_path}, {report_md}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/eval.yaml"))
    parser.add_argument("--run", action="store_true", help="执行生成与三快照评分")
    parser.add_argument("--resume", action="store_true", help="跳过已有完整预测与评分")
    parser.add_argument("--analyze", action="store_true", help="仅基于已有报告做 CPU 统计分析")
    args = parser.parse_args()
    cfg = load_eval_config(args.config)
    if args.run:
        run_eval(cfg, resume=args.resume)
    if args.analyze or not args.run:
        analyze(cfg)


if __name__ == "__main__":
    main()
