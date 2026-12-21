"""SQLite 执行器。固定查询在内存库运行，生成的查询在独立进程运行。"""

import base64
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
from dataclasses import asdict, dataclass
from time import perf_counter


@dataclass
class ExecutionResult:
    status: str
    columns: list[str]
    rows: list[tuple]
    error_code: str | None
    elapsed_ms: float
    truncated: bool
    attempts: int


def _reject(code="not_allowed"):
    return ExecutionResult("rejected", [], [], code, 0, False, 0)


def _encode(value):
    if isinstance(value, bytes):
        return {"blob": base64.b64encode(value).decode("ascii")}
    raise TypeError(type(value))


def _size(value, budget):
    # 序列化前先过滤明显超限的字段。
    if sum(len(v) for v in value if isinstance(v, (str, bytes))) > budget:
        return budget + 1
    return len(json.dumps(value, ensure_ascii=False, default=_encode,
                          separators=(",", ":")).encode("utf-8"))


_FUNCTIONS = frozenset("""
abs avg ceil ceiling char coalesce concat concat_ws count cume_dist current_date
current_time current_timestamp date datetime dense_rank exp first_value floor
format glob group_concat hex ifnull iif instr json json_array json_array_length
json_extract json_group_array json_group_object json_object json_quote json_type
json_valid lag last_value lead length like likelihood likely ln log log10 lower
ltrim max min mod nth_value ntile nullif percent_rank pow power printf quote
random rank replace round row_number rtrim sign sqrt strftime string_agg substr
substring sum time timediff total trim typeof unicode unixepoch unlikely upper
julianday -> ->>
""".split())


# 默认只公开合成订单库的业务字段。其他库由调用方显式传入权限。
SALES_COLUMNS = {"orders": ("id", "day", "paid_cents"), "refunds": ("order_id", "cents")}


def _validate(sql):
    from sqlglot import parse, exp
    from sqlglot.errors import SqlglotError

    try:
        trees = [t for t in parse(sql, read="sqlite")
                 if t is not None and not isinstance(t, exp.Semicolon)]
    except (SqlglotError, RecursionError, ValueError):
        return ExecutionResult("error", [], [], "syntax_error", 0, False, 0)
    if len(trees) != 1:
        return _reject()
    allowed = (exp.Select, exp.Union, exp.Intersect, exp.Except)
    if not isinstance(trees[0], allowed):
        return _reject()
    for node in trees[0].walk():
        if isinstance(node, (exp.DDL, exp.DML, exp.Command, exp.Into, exp.Pragma,
                             exp.Transaction, exp.Attach, exp.Detach, exp.Lock)):
            return _reject()
        if isinstance(node, exp.Table) and not isinstance(node.this, exp.Identifier):
            return _reject()
    return None


def _query(db, sql, max_rows, timeout_ms, max_bytes, permissions):
    if hasattr(db, "enable_load_extension"):
        db.enable_load_extension(False)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA temp_store=MEMORY")
    if hasattr(db, "setlimit"):
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, max(max_bytes, 65536))
        db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 256)
        db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 0)

    denied = False

    def authorize(action, arg1, arg2, schema, source):
        nonlocal denied
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and schema in ("main", None):
            table = arg1.lower()
            if (table in permissions and not table.startswith("sqlite_")
                    and (not arg2 or arg2.lower() in permissions[table])):
                return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and arg2.lower() in _FUNCTIONS:
            return sqlite3.SQLITE_OK
        denied = True
        return sqlite3.SQLITE_DENY

    def elapsed():
        return (perf_counter() - start) * 1000

    def failure(code):
        return ExecutionResult("error", [], [], code, elapsed(), False, 1)

    start = perf_counter()
    db.set_authorizer(authorize)
    db.set_progress_handler(lambda: elapsed() >= timeout_ms, 100)
    try:
        cursor = db.execute(sql)
        columns = [item[0] for item in cursor.description]
        used = _size(columns, max_bytes)
        if used > max_bytes:
            return failure("result_too_large")
        rows = []
        truncated = False
        for row in cursor:
            if elapsed() >= timeout_ms:
                return failure("timeout")
            if len(rows) == max_rows:
                truncated = True
                break
            used += _size(row, max_bytes - used)
            if used > max_bytes:
                truncated = True
                break
            rows.append(row)
        if elapsed() >= timeout_ms:
            return failure("timeout")
        return ExecutionResult("ok", columns, rows, None, elapsed(), truncated, 1)
    except (sqlite3.Warning, sqlite3.Error) as exc:
        message = str(exc)
        if denied or "one statement" in message:
            return _reject()
        if isinstance(exc, (sqlite3.InternalError, sqlite3.InterfaceError)):
            raise
        if type(exc) is sqlite3.DatabaseError:
            raise
        if message.startswith(("disk I/O", "database is locked", "unable to open",
                               "database table is locked", "database or disk is full")):
            raise
        for prefix, code in (
            ("interrupted", "timeout"), ("no such column:", "unknown_column"),
            ("no such table:", "unknown_table"), ("no such function:", "unknown_function"),
            ("ambiguous column", "ambiguous_column"), ("incomplete input", "syntax_error"),
            ("unrecognized token", "syntax_error"), ("string or blob too big", "result_too_large"),
        ):
            if message.startswith(prefix):
                return failure(code)
        return failure("syntax_error" if "syntax error" in message else "sql_error")
    except MemoryError:
        return failure("resource_limit")


class Executor:
    """传入 db_id 到只读文件的映射。内存库工厂必须同时指定固定 queries。"""

    def __init__(self, databases, queries=None, *, max_rows=100, timeout_ms=500,
                 max_bytes=1048576, max_sql_bytes=16384, permissions=None):
        for limit in (max_rows, max_bytes, max_sql_bytes):
            if type(limit) is not int or not 1 <= limit <= 2**31 - 1:
                raise ValueError("行数和字节上限必须为正整数且不超过 2^31-1")
        if type(timeout_ms) not in (int, float) or not math.isfinite(timeout_ms) or timeout_ms <= 0:
            raise ValueError("时间上限必须是正的有限数")
        policy = SALES_COLUMNS if permissions is None else permissions
        self.permissions = {k.lower(): sorted({c.lower() for c in cols})
                            for k, cols in policy.items()}
        self.databases = dict(databases)
        self.queries = None if queries is None else frozenset(queries)
        if queries is None and any(callable(db) for db in self.databases.values()):
            raise ValueError("生成的 SQL 需要文件快照")
        self.max_rows = max_rows
        self.timeout_ms = timeout_ms
        self.max_bytes = max_bytes
        self.max_sql_bytes = max_sql_bytes

    def execute(self, db_id: str, sql: str) -> ExecutionResult:
        source = self.databases[db_id]
        if not isinstance(sql, str) or "\x00" in sql:
            return _reject("invalid_sql")
        try:
            if len(sql) > self.max_sql_bytes or len(sql.encode("utf-8")) > self.max_sql_bytes:
                return _reject("sql_too_long")
        except UnicodeError:
            return _reject("invalid_sql")
        if self.queries is not None and sql not in self.queries:
            return _reject()
        invalid = _validate(sql)
        if invalid is not None:
            return invalid
        limits = (self.max_rows, self.timeout_ms, self.max_bytes, self.permissions)
        if callable(source):
            with source() as db:
                return _query(db, sql, *limits)

        path = Path(source).resolve(strict=True)
        if not path.is_file():
            raise ValueError("快照必须是文件")
        payload = json.dumps([path.as_uri() + "?mode=ro", sql, *limits]).encode()
        start = perf_counter()
        try:
            process = subprocess.run(
                [sys.executable, "-I", "-S", str(Path(__file__).resolve())],
                input=payload, capture_output=True, timeout=self.timeout_ms / 1000,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired:
            return ExecutionResult("error", [], [], "timeout",
                                   (perf_counter() - start) * 1000, False, 1)
        if process.returncode:
            raise RuntimeError(f"快照进程失败 ({process.returncode})，请检查权限、快照和运行环境")
        result = ExecutionResult(**json.loads(process.stdout))
        result.rows = [tuple(base64.b64decode(v["blob"]) if isinstance(v, dict) else v
                             for v in row) for row in result.rows]
        return result


def _restrict_process():
    import os

    if os.name == "nt":
        import ctypes as c
        from ctypes import wintypes as w

        class Label(c.Structure):
            _fields_ = [("sid", w.LPVOID), ("attributes", w.DWORD)]

        adv = c.WinDLL("advapi32", use_last_error=True)
        token = w.HANDLE()
        label = Label(None, 0x20)  # SE_GROUP_INTEGRITY
        sid = w.LPVOID()
        # 只修改当前子进程。低完整性级别限制对普通文件的写入。
        if not (adv.OpenProcessToken(w.HANDLE(-1), 0xE8, c.byref(token))
                and adv.ConvertStringSidToSidW("S-1-16-4096", c.byref(sid))
                and adv.AdjustTokenPrivileges(token, True, None, 0, None, None)):
            raise c.WinError(c.get_last_error())
        label.sid = sid
        if not adv.SetTokenInformation(token, 25, c.byref(label),
                                       c.sizeof(label) + adv.GetLengthSid(sid)):
            raise c.WinError(c.get_last_error())
    else:
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if os.geteuid() == 0:
            import pwd
            user = pwd.getpwnam("nobody")
            os.setgroups([])
            os.setgid(user.pw_gid)
            os.setuid(user.pw_uid)


def _worker():
    from contextlib import closing

    _restrict_process()
    uri, statement, *limits = json.load(sys.stdin.buffer)
    with closing(sqlite3.connect(uri, uri=True, timeout=0, cached_statements=0)) as conn:
        if not conn.execute("PRAGMA hard_heap_limit=67108864").fetchone():
            raise RuntimeError("SQLite 无法设置堆上限")
        conn.execute("SELECT count(*) FROM sqlite_schema").fetchone()
        answer = _query(conn, statement, *limits)
    sys.stdout.buffer.write(json.dumps(asdict(answer), default=_encode).encode())


if __name__ == "__main__":
    _worker()
