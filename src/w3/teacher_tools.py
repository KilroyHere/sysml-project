"""Perlmutter-side MCP adapter and separate offline grader for cold-start W3 traces."""
import json
import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
base = here.parent
sys.path[:0] = [str(base / "traces/62253159/agent"), str(base / "traces/62253159")]
import run_w as agent
import sql_context as context

tasks = [json.loads(l) for l in (here / "teacher_private.jsonl").read_text().splitlines()]
specs = [s["function"] for s in [*agent.tools.TOOL_SPECS, context.CATALOG]]
original_connect = agent.tools.connect


def connect(db):
    con = original_connect(db)
    con.execute("SET enable_external_access=false")
    return con


agent.tools.connect = connect


def public(alternate=False):
    shared = Path(os.environ.get("W3_SHARED", "/global/cfs/cdirs/m4999/team19/ap2568/dbkv-data/w3"))
    if alternate:
        sys.path.insert(0, str(base / "dbkv/harness/w3"))
        import build_w3 as w
        templates = {t["id"]: t for t in w.load_pool(verbose=False)[0]}
    for task in tasks:
        brief = (shared / f"brief_{task['bench']}_compact.txt").read_text().strip()
        phrasing = task["phrasing_id"]
        question = task["question"]
        if alternate:
            template = templates[task["template_id"]]
            choices = [i for i in range(len(template["phrasings"])) if i != phrasing]
            phrasing = choices[0]
            question, sql = w.T.render(template, task["params"], phrasing)
            assert sql == task["gold_sql"]
        print(json.dumps(dict(qid=task["qid"], tenant=task["tenant"], phrasing_id=phrasing, question=question,
                              system=(agent.SYSTEM + context.HINT).format(max_turns=15) + "\n\nDatabase schema:\n" + brief,
                              tools=specs)))


def serve(index, attempt):
    task = tasks[index]
    db = task["db_path"]
    log = (here / f"{task['qid']}-{attempt}-tools.jsonl").open("a", buffering=1)

    class Trace:
        def emit(self, event, **fields):
            log.write(json.dumps(dict(event=event, **fields), default=str) + "\n")

    with connect(db) as con:
        tables = {name.lower() for (name,) in con.execute("show tables").fetchall()}
    context.install(agent.tools, Trace(), {db: tables})
    context.TURN.set(dict(task_id=task["qid"], worker=0, tool_index=0, request_id=attempt,
                          question_terms=context.terms(task["question"])))
    names = {s["name"] for s in specs}
    for line in sys.stdin:
        req = json.loads(line)
        if "id" not in req:
            continue
        reply = dict(jsonrpc="2.0", id=req["id"])
        method = req["method"]
        try:
            if method == "initialize":
                result = dict(protocolVersion=req["params"]["protocolVersion"], capabilities={"tools": {}},
                              serverInfo={"name": "w3", "version": "1"})
            elif method == "tools/list":
                result = {"tools": [dict(name=s["name"], description=s["description"], inputSchema=s["parameters"],
                                         annotations={"readOnlyHint": True}) for s in specs]}
            elif method == "tools/call":
                name = req["params"]["name"]
                if name not in names:
                    raise ValueError("unknown tool")
                output, _ = agent.tools.call(db, name, req["params"].get("arguments", {}))
                result = {"content": [{"type": "text", "text": output}]}
            elif method in ("resources/list", "resources/templates/list"):
                result = {"resources" if method == "resources/list" else "resourceTemplates": []}
            elif method == "ping":
                result = {}
            else:
                raise ValueError(f"unsupported method {method}")
            reply["result"] = result
        except Exception as exc:
            reply["error"] = dict(code=-32603, message=str(exc))
        print(json.dumps(reply), flush=True)


def grade():
    by_id = {t["qid"]: t for t in tasks}
    for line in sys.stdin:
        row = json.loads(line)
        task = by_id[row["qid"]]
        sql = agent.final_sql(row["final"])
        correct = False
        error = "missing final fenced SQL"
        if sql:
            cols, rows, _, error, _ = agent.tools.run_query(task["db_path"], sql, agent.tools.TIMEOUT_S, 1000)
            correct = (not error and len(cols) == task["gold_ncols"] and len(rows) <= 1000
                       and agent.tools.canon(rows) == task["gold_rows"])
        print(json.dumps(dict(qid=row["qid"], correct=bool(correct), error=error, sql=sql)), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        serve(int(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] in ("public", "alternate"):
        public(sys.argv[1] == "alternate")
    elif sys.argv[1] == "grade":
        grade()
