"""Per-worker result caches and live catalogs for immutable W3 DuckDB files."""

from collections import OrderedDict
from concurrent.futures import Future
from contextvars import ContextVar
from functools import lru_cache
import json
import re
import threading
import time
import uuid

import numpy as np
import sqlglot
from sqlglot import exp

DEFAULT_CATALOG_K = 10
DEFAULT_CATALOG_CHARS = 32768

TURN = ContextVar("agent_turn")
CALL = ContextVar("agent_tool_call", default=None)
CATALOG = {
    "type": "function",
    "function": {
        "name": "cached_queries",
        "description": "Retrieve a short list of SQL for this task from this database's query catalog. Optional terms focus the search on a particular tool step.",
        "parameters": {"type": "object", "properties": {"terms": {
            "type": "array", "items": {"type": "string"}, "maxItems": 12,
            "description": "Specific tables, columns, values or aggregates needed for this step."
        }}, "additionalProperties": False},
    },
}
HINT = (
    " Before writing SQL, use cached_queries to inspect completed and RUNNING queries on this database. "
    "If the tables, filters, parameters, aggregation and requested columns fit, submit that SQL verbatim "
    "to execute_sql to reuse the result or join its execution. Recheck before an expensive query. "
    "Candidates can have different dates, literals or grouping. If a candidate needs edits, "
    "execute your edited SQL. You may pass specific columns or values as terms when looking up a subtask. "
    "When none fits, write the SQL this question requires. Verify the final answer independently."
)


def eligible(sql, tables):
    try:
        trees = sqlglot.parse(sql, read="duckdb")
    except (ValueError, sqlglot.errors.SqlglotError, RecursionError):
        return "unparsed"
    if len(trees) != 1 or not isinstance(trees[0], exp.Select) or trees[0].args.get("with_"):
        return "not_plain_select"
    tree = trees[0]
    if any(s.args.get("limit") and not s.args.get("order") for s in tree.find_all(exp.Select)):
        return "unordered_limit"
    # Only functions known to be deterministic on the benchmark snapshots.
    allowed = {
        "COUNT",
        "SUM",
        "AVG",
        "MIN",
        "MAX",
        "ROUND",
        "ABS",
        "COALESCE",
        "CAST",
        "EXTRACT",
        "YEAR",
        "MONTH",
        "DAY",
        "SUBSTRING",
        "LOWER",
        "UPPER",
        "CASE",
        "IF",
        "AND",
        "OR",
        "DATE_TRUNC",
        "TIMESTAMP_TRUNC",
        "NULLIF",
    }
    if any(f.sql_name() not in allowed for f in tree.find_all(exp.Func)):
        return "unapproved_function"
    if any(
        t.db or t.catalog or not isinstance(t.this, exp.Identifier) or t.name.lower() not in tables
        for t in tree.find_all(exp.Table)
    ):
        return "non_benchmark_source"
    if any(
        type(n).__name__
        in {
            "Into",
            "Lock",
            "TableSample",
            "Sample",
            "Parameter",
            "Placeholder",
            "CurrentUser",
            "SessionUser",
            "CurrentRole",
        }
        for n in tree.walk()
    ):
        return "context_dependent"
    return None


_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = frozenset("a an and are as at be by each for from in is of on or that the to what which with".split())


def terms(text):
    return frozenset(_WORD.findall(text.casefold())) - _STOP


@lru_cache(maxsize=1)
def _load_cuda():
    import ctypes as ct
    from ctypes.util import find_library
    runtime = ct.CDLL(find_library("cudart") or "libcudart.so")
    ptr = ct.c_void_p
    for name, signature in {
        "cudaSetDevice": [ct.c_int], "cudaMalloc": [ct.POINTER(ptr), ct.c_size_t],
        "cudaMemcpy": [ptr, ptr, ct.c_size_t, ct.c_int], "cudaFree": [ptr]
    }.items():
        fn = getattr(runtime, name)
        fn.argtypes = signature
        fn.restype = ct.c_int
    return runtime


def _cuda_check(status):
    if status:
        raise RuntimeError(f"CUDA catalog transfer failed with runtime error {status}")


class VramSnapshot:
    """One task's UTF-8 tool response, outside the model's KV cache."""
    def __init__(self, text, worker):
        import ctypes as ct
        self.runtime = _load_cuda()
        self.worker = worker
        self.ptr = ct.c_void_p()
        raw = text.encode("utf-8")
        self.nbytes = len(raw)
        _cuda_check(self.runtime.cudaSetDevice(worker))
        _cuda_check(self.runtime.cudaMalloc(ct.byref(self.ptr), self.nbytes))
        try:
            _cuda_check(self.runtime.cudaMemcpy(self.ptr, raw, self.nbytes, 1))
        except BaseException:
            self.close()
            raise

    def read(self):
        import ctypes as ct
        host = ct.create_string_buffer(self.nbytes)
        try:
            _cuda_check(self.runtime.cudaSetDevice(self.worker))
            _cuda_check(self.runtime.cudaMemcpy(host, self.ptr, self.nbytes, 2))
            return host.raw.decode("utf-8")
        finally:
            self.close()

    def close(self):
        if self.ptr.value is not None:
            _cuda_check(self.runtime.cudaSetDevice(self.worker))
            _cuda_check(self.runtime.cudaFree(self.ptr))
            self.ptr.value = None

    def __del__(self):
        # A cancelled executor await can discard its result before the task owns it.
        if getattr(self, "ptr", None):
            self.close()


class Catalog:
    def __init__(self, capacity=256, preformat=False):
        self.capacity = capacity
        self.preformat = preformat
        self.ready = OrderedDict()
        self.running = {}
        self.lock = threading.Lock()

    def view(self, status, sql, columns, row_count):
        view = dict(status=status, sql=sql, columns=columns, row_count=row_count)
        return json.dumps(view, ensure_ascii=False, separators=(",", ":")) if self.preformat else view

    def reserve(self, key, source, analytical, task=None, *, admit=True, gold_only=False):
        with self.lock:
            if key in self.ready and (not gold_only or self.ready[key].get("gold")):
                self.ready.move_to_end(key)
                return "hit", self.ready[key]
            if gold_only:
                return "bypass", None
            if key in self.running:
                return "coalesced", self.running[key]
            entry = dict(source=source, future=Future(), started_ns=time.time_ns(), analytical=analytical,
                         admit=admit)
            if analytical:
                task = task or {}
                entry.update(origin=task.get("task_id"), vector=task.get("embedding"), terms=terms(key[1]),
                             view=self.view("RUNNING", key[1], None, None))
            self.running[key] = entry
            return "miss", entry

    def seed_gold(self, key, source, task, columns, rows):
        future = Future()
        future.set_result((columns, rows, 0., None, None))
        entry = dict(source=source, analytical=True, gold=True, future=future,
                     origin=task["task_id"], vector=task["embedding"], terms=terms(key[1]),
                     view=self.view("CACHED", key[1], columns, len(rows)))
        with self.lock:
            if key in self.running:
                self.running[key]["superseded"] = True
            self.ready[key] = entry
            self.ready.move_to_end(key)
            if len(self.ready) > self.capacity:
                return self.ready.popitem(last=False)[1]["source"]

    def publish(self, key, entry, result, count):
        evicted = None
        with self.lock:
            del self.running[key]
            if result[3] is None and entry["admit"] and not entry.get("superseded", False):
                if entry["analytical"]:
                    entry["view"] = self.view("CACHED", key[1], result[0], count)
                self.ready[key] = entry
                if len(self.ready) > self.capacity:
                    _, old = self.ready.popitem(last=False)
                    evicted = old["source"]
            entry["future"].set_result(result)
        return evicted

    def fail(self, key, entry, error):
        with self.lock:
            self.running.pop(key, None)
            entry["future"].set_exception(error)

    def retrieve(self, db, task, hints, *, live=True, policy="relevant",
                 k=DEFAULT_CATALOG_K, max_chars=DEFAULT_CATALOG_CHARS):
        """Return whole, copyable SQL entries and an audit record for this point-in-time lookup."""
        started = time.monotonic_ns()
        candidates = []
        caller = task.get("task_id")
        with self.lock:
            # Freeze the visible status here. Publishing replaces the view instead of mutating it.
            for entries in ((self.running, self.ready) if live else (self.ready,)):
                candidates.extend((e, e["view"]) for key, e in reversed(entries.items())
                                  if key[0] == db and e["analytical"] and (caller is None or caller != e["origin"])
                                  and not (entries is self.running and key in self.ready))
        vector = task.get("embedding")
        lexical = terms(" ".join(hints)) if hints else task.get("question_terms", frozenset())
        semantic = {}
        if policy == "relevant" and vector is not None:
            origins = {e["origin"]: e["vector"] for e, _ in candidates if e["vector"] is not None}
            if origins:
                matrix = np.stack(list(origins.values()))
                # Small exact scan, avoid spinning up a BLAS thread team for one query.
                semantic = dict(zip(origins, np.einsum("ij,j->i", matrix, vector).tolist()))
        ranked = []
        for entry, view in candidates:
            cosine = semantic.get(entry["origin"])
            overlap = len(lexical & entry["terms"]) / len(lexical) if lexical and policy == "relevant" else 0.
            score = overlap if cosine is None else .8 * cosine + .2 * overlap
            ranked.append((score, cosine, overlap, entry["source"], view))
        if policy == "relevant":
            ranked.sort(key=lambda item: item[0], reverse=True)  # stable ties retain live/recency order
        parts, selected, oversized = [], [], []
        chars = 2  # JSON array brackets
        for score, cosine, overlap, source, view in ranked:
            piece = view if self.preformat else json.dumps(view, ensure_ascii=False, separators=(",", ":"))
            cost = len(piece) + bool(parts)
            if chars + cost > max_chars:
                oversized.append(source)
                continue
            chars += cost
            parts.append(piece)
            selected.append(dict(source=source, score=score, cosine=cosine, lexical=overlap))
            if len(parts) == k:
                break
        text = "[" + ",".join(parts) + "]" if parts else "(no matching catalog entries yet)"
        return text, dict(policy=policy, k=k, max_chars=max_chars, candidate_count=len(candidates),
                          candidate_sources=[e["source"] for e, _ in candidates], selected=selected,
                          skipped_for_budget=oversized, response_chars=len(text),
                          retrieval_ns=time.monotonic_ns() - started)


def install(tools, trace, tables, *, scope="private", awareness="live", full_results=True, result_trace=None,
            catalog_policy="relevant", catalog_k=DEFAULT_CATALOG_K, catalog_chars=DEFAULT_CATALOG_CHARS,
            gold_enabled=False, preformat=False):
    if catalog_policy not in ("recent", "relevant") or catalog_k < 1 or catalog_chars < 64:
        raise ValueError("Catalog requires a supported policy, k >= 1 and a character budget >= 64")
    original_call = tools.call
    result_trace = result_trace or trace
    catalogs = [Catalog(256, preformat) for _ in range(4)] if scope == "private" else [Catalog(1024, preformat)]

    def execute(db, sql, timeout, max_rows, source, fields, full):
        start = time.perf_counter()
        con = timer = None
        cols, preview, count = [], [], 0
        try:
            con = tools.connect(db)
            timer = threading.Timer(timeout, con.interrupt)
            timer.daemon = True
            timer.start()
            cur = con.execute(sql)
            cols = [d[0] for d in cur.description]
            trace.emit(
                "sql_schema",
                **fields,
                source=source,
                columns=cols,
                types=[str(d[1]) for d in cur.description],
            )
            limit = None if max_rows is None else max_rows + 1
            while True:
                size = 512 if full or limit is None else min(512, limit - count)
                if size == 0:
                    break
                chunk = cur.fetchmany(size)
                if not chunk:
                    break
                result_trace.emit("sql_rows", **fields, source=source, offset=count, rows=chunk)
                if limit is None:
                    preview.extend(chunk)
                elif len(preview) < limit:
                    preview.extend(chunk[: limit - len(preview)])
                count += len(chunk)
            complete = full or limit is None or count < limit
            result = cols, preview, time.perf_counter() - start, None, None
        except Exception as exc:
            complete = False
            result = [], [], time.perf_counter() - start, tools.classify(exc), str(exc)
        finally:
            if timer:
                timer.cancel()
            if con:
                con.close()
        trace.emit(
            "sql_end",
            **fields,
            source=source,
            fetched_rows=count,
            complete=complete,
            runtime_s=result[2],
            error=result[3],
            detail=result[4],
        )
        return result, count if complete else None

    def run_query(db, sql, timeout=tools.TIMEOUT_S, max_rows=None):
        task = TURN.get()
        call = CALL.get()
        fields = dict(
            task_id=task["task_id"],
            worker=task["worker"],
            request_id=task["request_id"],
            call_id=call["id"] if call else None,
        )
        primary = bool(call and call["name"] == "execute_sql" and sql == call["sql"])
        role = "agent_sql" if primary else ("tool_internal" if call else "grading")
        key = (db, sql, max_rows)
        catalog = catalogs[task["worker"] if scope == "private" else 0]
        source = uuid.uuid4().hex
        metadata = call and call["name"] in ("list_tables", "describe_table")
        reason = "disabled" if awareness == "off" else (eligible(sql, tables[db]) if primary else role)
        if metadata and awareness != "off":
            reason = None
        if reason is None:
            admit = not (primary and task.get("gold_seed_task"))
            outcome, entry = catalog.reserve(key, source, primary, task, admit=admit)
        elif primary and gold_enabled and awareness != "off":
            outcome, entry = catalog.reserve(key, source, primary, task, gold_only=True)
            if outcome == "hit":
                reason = None
        else:
            outcome, entry = "bypass", None
        trace.emit(
            "sql_lookup",
            **fields,
            lookup=source,
            source=entry["source"] if entry else source,
            role=role,
            db=db,
            sql=sql,
            outcome=outcome,
            bypass_reason=reason,
        )
        if outcome in ("hit", "coalesced"):
            begin = time.monotonic_ns()
            cols, rows, _, error, msg = entry["future"].result()
            if entry.get("gold") and max_rows is not None:
                rows = rows[:max_rows + 1]
            trace.emit(
                "sql_reuse",
                **fields,
                lookup=source,
                source=entry["source"],
                outcome=outcome,
                wait_ns=time.monotonic_ns() - begin,
                error=error,
            )
            return cols, rows, 0.0, error, msg
        try:
            result, count = execute(
                db, sql, timeout, max_rows, source, fields, full_results and role in ("agent_sql", "grading")
            )
        except BaseException as exc:
            if entry:
                catalog.fail(key, entry, exc)
            raise
        if entry:
            evicted = catalog.publish(key, entry, result, count)
            trace.emit("cache_publish", **fields, source=source, stored=result[3] is None and entry["admit"]
                       and not entry.get("superseded", False), evicted=evicted)
        return result

    def retrieve(db, task, hints):
        catalog = catalogs[task["worker"] if scope == "private" else 0]
        return catalog.retrieve(db, task, hints, live=awareness == "live", policy=catalog_policy,
                                k=catalog_k, max_chars=catalog_chars)

    def call(db, name, args):
        task = TURN.get()
        tool_id = uuid.uuid4().hex
        # Aryan executes a turn's tool calls in model order, including malformed-argument fallbacks.
        task["tool_index"] += 1
        fields = dict(
            task_id=task["task_id"],
            worker=task["worker"],
            request_id=task["request_id"],
            call_id=tool_id,
            tool_index=task["tool_index"],
            tool=name,
        )
        ctx = CALL.set(dict(id=tool_id, name=name, sql=args.get("sql") if isinstance(args, dict) else None))
        trace.emit("tool_start", **fields, args=args)
        start = time.monotonic_ns()
        try:
            if name == "cached_queries" and awareness != "off":
                hints = args.get("terms", []) if isinstance(args, dict) else []
                hints = [word[:96] for word in hints[:12] if isinstance(word, str)] if isinstance(hints, list) else []
                pending = task.pop("vram_snapshot", None)
                readback_ns = None
                if pending is not None and not hints:
                    snapshot, audit = pending
                    read_start = time.monotonic_ns()
                    text = snapshot.read()
                    readback_ns = time.monotonic_ns() - read_start
                    del snapshot, pending
                    origin = "staged_vram"
                else:
                    if pending is not None:
                        pending[0].close()
                    text, audit = retrieve(db, task, hints)
                    origin = "fresh_catalog"
                trace.emit("catalog_lookup", **fields, db=db, hints=hints, lookup_origin=origin,
                           vram_read_and_free_ns=readback_ns, **audit)
                info = dict(sql=None, rows=len(audit["selected"]), error=None, runtime_s=0.0)
            else:
                text, info = original_call(db, name, args)
            trace.emit("tool_end", **fields, result=text, info=info, elapsed_ns=time.monotonic_ns() - start)
            return text, info
        except Exception as exc:
            trace.emit("tool_exception", **fields, error=repr(exc))
            raise
        finally:
            CALL.reset(ctx)

    tools.run_query = run_query
    tools.call = call
    if awareness != "off":
        tools.TOOL_SPECS = [*tools.TOOL_SPECS, CATALOG]
    def seed(db, task, record, prepared):
        source = uuid.uuid4().hex
        rows, columns = prepared["rows"], prepared["columns"]
        catalog = catalogs[task["worker"] if scope == "private" else 0]
        evicted = catalog.seed_gold((db, record["gold_sql"], tools.MAX_ROWS), source, task, columns, rows)
        trace.emit("gold_cache_seed", task_id=task["task_id"], worker=task["worker"], db=db,
                   stream_index=task["stream_index"], qid=record["qid"], source=source,
                   sql=record["gold_sql"], columns=columns, row_count=len(rows), evicted=evicted)
        result_trace.emit("sql_rows", task_id=task["task_id"], worker=task["worker"], source=source,
                          offset=0, rows=rows)

    return retrieve, seed
