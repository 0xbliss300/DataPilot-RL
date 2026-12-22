"""Score saved generations using the restricted D1 file executor."""
import json
from pathlib import Path
import re
import sqlite3
from contextlib import closing
from tempfile import TemporaryDirectory
from .compare import compare
from .dataset import COLUMNS, compare_spec, digest, populate, records
from .executor import Executor


def score(task, output):
    if task["id"] != output["id"]:
        raise ValueError("Wrong task order")
    sql = output["raw"].strip()
    fenced = re.fullmatch(r"```(?:sql|sqlite)?\s*(.*?)\s*```", sql, re.I | re.S)
    if fenced:
        sql = fenced[1]
    spec = compare_spec(task)
    details = {}
    with TemporaryDirectory() as folder:
        for snapshot in task["snapshots"]:
            name = snapshot["variant"]
            path = Path(folder) / f"{name}.db"
            tables = records(task["split"], task["seed"], name)
            if digest(tables) != snapshot["data_hash"]:
                raise ValueError("Snapshot drift")
            with closing(sqlite3.connect(path)) as db:
                populate(db, tables)
            executor = Executor({name: path}, permissions=COLUMNS, timeout_ms=2000)
            gold = executor.execute(name, task["gold_sql"])
            gold_rows = gold.rows if spec.ordered else sorted(gold.rows)
            if gold.status != "ok" or gold.truncated or digest(gold_rows) != snapshot["result_hash"]:
                raise ValueError(f"Invalid reference for {task['id']}")
            if not output["complete"]:
                details[name] = dict(matched=False, reason="TRUNCATED", status="skipped")
                continue
            actual = executor.execute(name, sql)
            result = compare(actual, gold, spec)
            details[name] = dict(matched=result.matched, reason=actual.error_code or result.reason,
                                 status=actual.status, elapsed_ms=actual.elapsed_ms)
    return dict(**output, sql=sql, parse_status="fenced" if fenced else "raw", snapshots=details,
                ex=int(all(x["matched"] for x in details.values())))


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()]


if __name__ == "__main__":
    dev = [t for t in read("data/manifests/dev.jsonl") if t["kind"] == "sql"]
    predictions = read("artifacts/base-outputs.jsonl")
    if len(predictions) != len(dev):
        raise ValueError(f"Expected {len(dev)} dev predictions, got {len(predictions)}")
    rows = [score(t, p) for t, p in zip(dev, predictions, strict=True)]
    Path("reports/base-dev.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    print("EX", sum(r["ex"] for r in rows), "/", len(rows))
